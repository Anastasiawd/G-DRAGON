#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BM25（稀疏） vs DPR（密集）——用 query 检索 collections.json 的 name
-----------------------------------------------------------------
- 输入 QA：若干 JSONL 文件，每行 {"query": ..., "label": ...}，其中 label 为 GT（规范名称）
- 输入集合：collections.json（含若干 {"name": "学院/学科楼-法学院", "centroid": [...]}）
- 检索库：collections.json 的所有 name（去重）
- 评价：用 query 在检索库上搜，取 Top@K 与 GT 比较；
        统计 Top@1/3/5/10、MRR@10、MeanRank、覆盖率

依赖：
    pip install -U rank-bm25 transformers torch jieba tqdm

用法示例：
    python eval_retrieval_collections.py \
        --qa-files data/*.jsonl \
        --collections data/collections.json \
        --topk 10 --tokenizer char --device auto --dpr-variant multiset --tqdm

仅 BM25：
    python eval_retrieval_collections.py --qa-files data/*.jsonl --collections data/collections.json --no-dpr --tqdm
仅 DPR：
    python eval_retrieval_collections.py --qa-files data/*.jsonl --collections data/collections.json --no-bm25 --tqdm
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
# 读取数据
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
                    # 兼容结尾多一个逗号的情况
                    line = line.rstrip(',')
                    obj = json.loads(line)
                if 'query' in obj and 'label' in obj:
                    rows.append({'query': str(obj['query']), 'label': str(obj['label'])})
    if not rows:
        raise RuntimeError("未读取到任何样本（请检查 --qa-files 路径）")
    return rows


def read_collections(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 兼容多种包裹结构：[{...}], [[{...}]], {"features": [{"properties": {"name": ...}}]}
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
        raise RuntimeError("collections.json 里未解析到任何含 name 的对象")
    return items

# -------------------------
# 规范化 & 分词
# -------------------------
_normalize_table = {
    '—': '-', '–': '-', '−': '-', '。': '.', '，': ',', '／': '/', '\\': '/', '（': '(', '）': ')', '【': '[', '】': ']',
}

def normalize_text(s: str) -> str:
    s = s.strip()
    for k, v in _normalize_table.items():
        s = s.replace(k, v)
    s = re.sub(r"\s+", " ", s)
    return s

# 中文+英文/数字混合；中文按字切，英文/数字成段，"-/" 保留为分隔线索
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

# 将集合 name 转为 DPR 语境下的 “context 文本”
# 例如："学院/学科楼-法学院" -> "学院 学科楼 法学院"
def ctx_expand(name: str) -> str:
    s = normalize_text(name)
    return s.replace('/', ' ').replace('-', ' ')

# -------------------------
# 指标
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
    covered: int  # 可评估样本（其 GT 存在于 collections）
    oov: int      # GT 不在 collections 中的样本数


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
# BM25（稀疏）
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
# DPR（密集）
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
        # 预编码 passages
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
# 评估流程（加入 tqdm）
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
    # 语料：collections 的 name 列表（唯一）
    names: List[str] = []
    seen = set()
    for it in collections:
        n = normalize_text(str(it.get('name', '')))
        if n and n not in seen:
            seen.add(n)
            names.append(n)

    id2name = names
    name2id = {n: i for i, n in enumerate(names)}

    print(f"样本数: {len(qa)}；collections 唯一 name 数: {len(names)}")

    bm25 = BM25Searcher(docs=id2name, tokenizer=tokenizer) if run_bm25 else None
    dpr = DPRSearcher(passages=id2name, device=device, variant=dpr_variant) if run_dpr else None

    bm25_ranks: List[int] = []
    dpr_ranks: List[int] = []

    bm25_err = []  # (q, gt, pred)
    dpr_err = []

    covered = 0
    oov = 0
    oov_samples: List[Tuple[str, str]] = []   # ⭐ 保存 OOV 的 (query, label)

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
        gt = normalize_text(raw_gt)  # 与 collections 的 name 对齐

        if gt not in name2id:
            # 记录 OOV 样本
            oov += 1
            oov_samples.append((raw_q, raw_gt))
            if pbar is not None:
                pbar.update(1)
            elif idx % 200 == 0:
                print(f"已评估 {idx}/{len(qa)} … (当前 GT 不在 collections 中)")
            continue  # 无法评估该样本（其 GT 不在 collections 中）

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
            print(f"已评估 {idx}/{len(qa)} …")

    if pbar is not None:
        pbar.close()

    def summarize(name: str, ranks: List[int]):
        m = compute_metrics(ranks, topk, covered, oov)
        print(f"\n== {name} 结果 ==")
        print(f"Covered={m.covered}  OOV={m.oov}  (GT 不在 collections 的样本)")
        print(
            f"Top1={m.top1:.3f}  Top3={m.top3:.3f}  Top5={m.top5:.3f}  "
            f"Top10={m.top10:.3f}  MRR@10={m.mrr10:.3f}  MeanRank={m.mean_rank:.2f}"
        )
        return m

    bm = summarize('BM25', bm25_ranks) if (run_bm25 and bm25_ranks) else None
    dp = summarize('DPR', dpr_ranks) if (run_dpr and dpr_ranks) else None

    # ⭐ 打印 OOV 样本
    if oov_samples:
        max_print = 200  # 想全部打印就改成 len(oov_samples)
        print("\n-- OOV 样本（label 不在 collections.name 中）--")
        for i, (q_raw, gt_raw) in enumerate(oov_samples[:max_print], 1):
            print(f"{i:3d}. query={q_raw} | label={gt_raw}")
        if len(oov_samples) > max_print:
            print(f"... 其余 {len(oov_samples) - max_print} 条省略 ...")

    if bm25_err:
        print("\n-- BM25 典型错误(最多50)：q | gt | pred")
        for q, g, p in bm25_err:
            print(f"  {q} | {g} | {p}")
    if dpr_err:
        print("\n-- DPR 典型错误(最多50)：q | gt | pred")
        for q, g, p in dpr_err:
            print(f"  {q} | {g} | {p}")

    return bm, dp


# -------------------------
# CLI
# -------------------------

def main():
    ap = argparse.ArgumentParser(
        description='BM25 vs DPR：用 query 在 collections.json 的 name 上检索并对比 GT(label)'
    )

    # 如果你想有一个默认 QA 文件，可以改这里
    DEFAULT_QA = ["data/easy.jsonl"]

    ap.add_argument(
        '--qa-files',
        nargs='+',
        default=None,
        help='多个 JSONL 路径或通配符（含 query/label），例如 data/*.jsonl',
    )
    ap.add_argument(
        '--collections',
        default="data/collections.json",
        help='collections.json 路径',
    )
    ap.add_argument('--topk', type=int, default=10, help='评估前 K')
    ap.add_argument(
        '--tokenizer',
        choices=['char', 'jieba'],
        default='char',
        help='BM25 分词方式（默认字符级）',
    )
    ap.add_argument('--device', default='auto', help='DPR: cpu/cuda/auto')
    ap.add_argument(
        '--dpr-variant',
        choices=['multiset', 'single-nq'],
        default='multiset',
        help='DPR 预训练权重',
    )
    ap.add_argument('--no-bm25', action='store_true', help='只跑 DPR')
    ap.add_argument('--no-dpr', action='store_true', help='只跑 BM25')
    ap.add_argument('--tqdm', action='store_true', help='显示 tqdm 进度条')

    args = ap.parse_args()

    # 处理 qa-files：如果没传，就用 DEFAULT_QA
    qa_patterns: List[str] = args.qa_files if args.qa_files is not None else DEFAULT_QA

    # 展开通配符，只保留“真实文件”
    paths: List[str] = []
    for pattern in qa_patterns:
        # 如果本身就是一个文件，直接加
        if os.path.isfile(pattern):
            paths.append(pattern)
            continue

        # 否则当通配符用 glob 展开
        matched = glob.glob(pattern)
        for fp in matched:
            if os.path.isfile(fp):
                paths.append(fp)

    if not paths:
        print('未匹配到任何 QA 文件（请检查 --qa-files 或 DEFAULT_QA）', file=sys.stderr)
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
