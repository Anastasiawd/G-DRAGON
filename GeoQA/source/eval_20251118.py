# -*- coding: utf-8 -*-
"""Match queries to location names with standard or trie-constrained beam search.

Use qwen.py for dataset evaluation. Both modes use the same candidate list and prompt.
"""

import os, json, csv, argparse, sys
from typing import Any, Dict, List, Tuple, Optional, Callable

# =========================
# Environment and model defaults
# =========================
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

# plotting (headless)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HF_MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-14B-Instruct")
HF_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

_HF_TOK: Optional[AutoTokenizer] = None
_HF_MODEL_OBJ: Optional[AutoModelForCausalLM] = None

TRIE_END = -1
TokenTrie = Dict[int, "TokenTrie"]


# =============================================================================
# collections I/O
# =============================================================================
def load_collections(file_path: str) -> List[List[Dict[str, Any]]]:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Collections not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("collections must be list of groups (each a list of dicts)")
    return data


def extract_titles(collections) -> List[str]:
    titles: List[str] = []
    for group in collections:
        if isinstance(group, (list, tuple)):
            for item in group:
                if isinstance(item, dict):
                    name = str(item.get("name", "") or "").strip()
                    if name:
                        titles.append(name)
    # stable unique
    seen, uniq = set(), []
    for t in titles:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


# =============================================================================
# Dataset I/O
# =============================================================================
def read_dataset(path: str) -> List[Dict[str, Any]]:
    """Read JSON Lines or CSV records with query, label, and optional difficulty."""
    rows: List[Dict[str, Any]] = []
    if path.endswith(".csv"):
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


# =============================================================================
# Model loading
# =============================================================================
def load_hf_model() -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Cache the tokenizer and model across queries."""
    global _HF_TOK, _HF_MODEL_OBJ, HF_MODEL, HF_DTYPE

    if _HF_TOK is not None and _HF_MODEL_OBJ is not None:
        return _HF_TOK, _HF_MODEL_OBJ

    print(f"[HF] loading model: {HF_MODEL}")
    print(f"[HF] endpoint = {os.environ.get('HF_ENDPOINT', '(default)')}")

    tok = AutoTokenizer.from_pretrained(HF_MODEL, use_fast=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        HF_MODEL,
        torch_dtype=HF_DTYPE,
        device_map="auto",
    )

    # eos/pad fallback
    if tok.eos_token_id is None:
        for tok_str in ("</s>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid != tok.unk_token_id:
                tok.eos_token = tok_str
                break
    if mdl.config.eos_token_id is None:
        mdl.config.eos_token_id = tok.eos_token_id
    if mdl.config.pad_token_id is None:
        mdl.config.pad_token_id = mdl.config.eos_token_id

    # Reset sampling parameters for deterministic beam search.
    try:
        gc = mdl.generation_config
        gc.do_sample = False
        gc.temperature = 1.0
        gc.top_p = 1.0
        gc.top_k = 0
    except Exception:
        pass

    _HF_TOK, _HF_MODEL_OBJ = tok, mdl
    return tok, mdl


def infer_primary_device(model) -> torch.device:
    if hasattr(model, "hf_device_map") and isinstance(model.hf_device_map, dict):
        for dev_str in model.hf_device_map.values():
            if isinstance(dev_str, str) and dev_str not in ("cpu", "disk", "meta"):
                return torch.device("cuda" if dev_str == "cuda" else dev_str)
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cpu")


# =============================================================================
# Trie for constrained decoding
# =============================================================================
def tokenize_titles(titles: List[str], tok) -> List[List[int]]:
    return [tok.encode(t, add_special_tokens=False) for t in titles]


def build_token_trie(tokenized_titles: List[List[int]]) -> TokenTrie:
    root: TokenTrie = {}
    for token_ids in tokenized_titles:
        node = root
        for tid in token_ids:
            if tid not in node:
                node[tid] = {}
            node = node[tid]
        node.setdefault(TRIE_END, {})
    return root


def make_prefix_allowed_tokens_fn(trie: TokenTrie, tokenizer, prompt_len: int) -> Callable[[int, torch.Tensor], List[int]]:
    def _fn(batch_id: int, input_ids) -> List[int]:
        generated = input_ids.tolist()
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if generated and bos_id is not None and generated[0] == bos_id:
            generated = generated[1:]
        if len(generated) < prompt_len:
            return list(range(tokenizer.vocab_size))
        if len(generated) == prompt_len:
            return [tid for tid in trie.keys() if tid != TRIE_END] or [tokenizer.eos_token_id]
        node = trie
        for tid in generated[prompt_len:]:
            if tid not in node:
                return [tokenizer.eos_token_id]
            node = node[tid]
        if TRIE_END in node and len(node) == 1:
            return [tokenizer.eos_token_id]
        allowed = [tid for tid in node.keys() if tid != TRIE_END]
        return allowed or [tokenizer.eos_token_id]
    return _fn


# =============================================================================
# Shared prompt
# =============================================================================
def build_chatml_prompt_with_candidates(query: str, cand_names: List[str]) -> str:
    """Format the query and candidate list as ChatML for both retrieval modes."""
    q = (query or "").strip()

    system = (
        "Select the location name that best matches the user query.\n"
        "Choose exactly one entry from the candidate list. Copy its name verbatim.\n"
        "Omit the list number, explanations, quotation marks, and any extra text.\n"
    )

    lines = [f"Query\n{q}", "Candidate locations"]
    for i, name in enumerate(cand_names, 1):
        lines.append(f"{i}. {name}")
    lines.append("Return only the exact name of the best match.")

    user_block = "\n".join(lines)

    chatml = (
        "<|im_start|>system\n"
        f"{system}\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_block}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return chatml


# =============================================================================
# Generation (baseline vs constrained)
# =============================================================================
def build_prompt_tokens(tok: AutoTokenizer, prompt_text: str, device) -> Tuple[Dict[str, torch.Tensor], int]:
    enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = enc["input_ids"].shape[1]
    return enc, prompt_len


def _decode_beams(tok: AutoTokenizer, sequences: torch.Tensor, scores: List[float], prompt_len: int) -> List[Tuple[str, float]]:
    res: List[Tuple[str, float]] = []
    for seq, s in zip(sequences, scores):
        gen_ids = seq[prompt_len:]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        res.append((text, float(s)))

    # Keep the highest score for each unique name.
    best: Dict[str, float] = {}
    for t, s in res:
        if t not in best or s > best[t]:
            best[t] = s
    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
    return ranked


def generate_titles_baseline(
    query: str,
    candidate_titles: List[str],
    *,
    beam_size: int = 20,
    top_k: int = 5,
    max_new_tokens: int = 32,
    length_penalty: Optional[float] = None,
    early_stopping: Optional[bool] = None,
    seed: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """Run beam search with the candidates in the prompt."""
    tok, model = load_hf_model()
    dev = infer_primary_device(model)

    prompt_text = build_chatml_prompt_with_candidates(query, candidate_titles)
    enc, prompt_len = build_prompt_tokens(tok, prompt_text, dev)

    if seed is not None:
        torch.manual_seed(int(seed))

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        num_beams=beam_size,
        num_return_sequences=beam_size,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        output_scores=True,
        return_dict_in_generate=True,
    )
    if length_penalty is not None:
        gen_kwargs["length_penalty"] = float(length_penalty)
    if early_stopping is not None:
        gen_kwargs["early_stopping"] = bool(early_stopping)

    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)

    seqs = out.sequences
    scores = out.sequences_scores.tolist()
    ranked = _decode_beams(tok, seqs, scores, prompt_len)

    k = max(1, min(top_k, len(ranked), beam_size))
    return ranked[:k]


def generate_titles_constrained(
    query: str,
    candidate_titles: List[str],
    *,
    beam_size: int = 20,
    top_k: int = 5,
    max_new_tokens: int = 32,
    length_penalty: Optional[float] = None,
    early_stopping: Optional[bool] = None,
    seed: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """Restrict each generated token to a valid prefix in the candidate trie."""
    tok, model = load_hf_model()
    dev = infer_primary_device(model)

    prompt_text = build_chatml_prompt_with_candidates(query, candidate_titles)
    enc, prompt_len = build_prompt_tokens(tok, prompt_text, dev)

    tokenized = tokenize_titles(candidate_titles, tok)
    trie = build_token_trie(tokenized)
    prefix_fn = make_prefix_allowed_tokens_fn(trie, tok, prompt_len)

    if seed is not None:
        torch.manual_seed(int(seed))

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        num_beams=beam_size,
        num_return_sequences=beam_size,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        output_scores=True,
        return_dict_in_generate=True,
        prefix_allowed_tokens_fn=prefix_fn,
    )
    if length_penalty is not None:
        gen_kwargs["length_penalty"] = float(length_penalty)
    if early_stopping is not None:
        gen_kwargs["early_stopping"] = bool(early_stopping)

    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)

    seqs = out.sequences
    scores = out.sequences_scores.tolist()
    ranked = _decode_beams(tok, seqs, scores, prompt_len)

    k = max(1, min(top_k, len(ranked), beam_size))
    return ranked[:k]


# =============================================================================
# Predict & Eval
# =============================================================================
def pred_one(
    query: str,
    all_titles: List[str],
    mode: str = "constrained",
    cand_limit: int = 80,
    beam_size: int = 10,
    top_k: int = 5,
    max_new_tokens: int = 32,
    length_penalty: Optional[float] = None,
    early_stopping: Optional[bool] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Rank candidate titles for one query using the selected decoding mode."""
    cands = list(all_titles)
    if cand_limit and cand_limit > 0 and len(cands) > cand_limit:
        cands = cands[:cand_limit]

    if mode == "baseline":
        beams = generate_titles_baseline(
            query,
            cands,
            beam_size=beam_size,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            seed=seed,
        )
    else:
        beams = generate_titles_constrained(
            query,
            cands,
            beam_size=beam_size,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            seed=seed,
        )

    pred_name = beams[0][0] if beams else ""

    return {
        "query": query,
        "pred_name": pred_name,
        "cand_size": len(cands),
        "topk": beams,
    }


def _acc(ok: int, tot: int) -> float:
    return (ok / tot * 100.0) if tot else 0.0


def compute_summary(
    stats_top1: Dict[str, List[int]],
    stats_topk: Dict[str, List[int]],
    top_k: int,
) -> Dict[str, Any]:
    """Summarize hit counts and percentages for each difficulty level."""
    acc_top1 = {k: _acc(v[0], v[1]) for k, v in stats_top1.items()}
    acc_topk = {k: _acc(v[0], v[1]) for k, v in stats_topk.items()}

    counts_top1 = {k: {"ok": v[0], "total": v[1]} for k, v in stats_top1.items()}
    counts_topk = {k: {"ok": v[0], "total": v[1]} for k, v in stats_topk.items()}

    # Keep the original keys for the top-1 plotting routine.
    summary = {
        "top_k": top_k,
        "acc_top1": acc_top1,
        "acc_topk": acc_topk,
        "counts_top1": counts_top1,
        "counts_topk": counts_topk,
        "acc": acc_top1,
        "counts": counts_top1,
    }
    return summary



def plot_accuracy_bar(summary: Dict[str, Any], out_path: str, title: str = "Accuracy by Difficulty"):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    diffs = ["overall", "easy", "medium", "hard"]
    acc = [summary["acc"].get(d, 0.0) for d in diffs]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    ax.bar(diffs, acc)
    for i, v in enumerate(acc):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def evaluate(
    dataset_path: str,
    collections_path: str,
    mode: str = "constrained",
    cand_limit: int = 80,
    beam_size: int = 10,
    top_k: int = 5,
    max_new_tokens: int = 32,
    length_penalty: Optional[float] = None,
    early_stopping: Optional[bool] = None,
    seed: Optional[int] = None,
    save_pred: Optional[str] = None,
    use_tqdm: bool = False,
    plot_out: Optional[str] = None,
    save_summary: Optional[str] = None,
):
    collections = load_collections(collections_path)
    titles = extract_titles(collections)
    rows = read_dataset(dataset_path)

    top_k = min(beam_size, top_k)
    preds_out: List[Dict[str, Any]] = []

    # Each entry holds the hit count and the number of queries.
    stats_top1: Dict[str, List[int]] = {
        "overall": [0, 0],
        "easy": [0, 0],
        "medium": [0, 0],
        "hard": [0, 0],
    }
    stats_topk: Dict[str, List[int]] = {
        "overall": [0, 0],
        "easy": [0, 0],
        "medium": [0, 0],
        "hard": [0, 0],
    }

    pbar = None
    if use_tqdm:
        try:
            from tqdm import tqdm

            pbar = tqdm(total=len(rows), desc="Evaluating", ncols=100)
        except Exception as e:
            print(f"[Warn] tqdm unavailable ({e}); continuing without progress bar.")

    for i, r in enumerate(rows, 1):
        q = str(r["query"])
        expected = str(r["label"])
        diff = r.get("difficulty", "overall")

        out = pred_one(
            query=q,
            all_titles=titles,
            mode=mode,
            cand_limit=cand_limit,
            beam_size=beam_size,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            seed=seed,
        )

        pred_name = out["pred_name"]
        beams = out["topk"]  # [(title, score), ...]

        ok1 = int(pred_name == expected)

        okk = int(any(t == expected for t, _ in beams))

        out.update(
            {
                "expected": expected,
                "expected_type": "name",
                "difficulty": diff,
                "correct_top1": bool(ok1),
                "correct_topk": bool(okk),
            }
        )

        preds_out.append(out)

        # Count each query once per applicable group.
        for group in (("overall", diff) if diff and diff != "overall" else ("overall",)):
            for stats, hit in ((stats_top1, ok1), (stats_topk, okk)):
                counts = stats.setdefault(group, [0, 0])
                counts[0] += hit
                counts[1] += 1

        if pbar is not None:
            overall_top1 = _acc(*stats_top1["overall"])
            overall_topk = _acc(*stats_topk["overall"])
            pbar.update(1)
            pbar.set_postfix_str(
                f"top1={overall_top1:.2f}% top{top_k}={overall_topk:.2f}%"
            )

    if pbar is not None:
        pbar.close()

    summary = compute_summary(stats_top1, stats_topk, top_k=top_k)

    print("\n[Eval] Accuracy")
    for k in ("overall", "easy", "medium", "hard"):
        ok1, tot1 = stats_top1.get(k, (0, 0))
        okk, totk = stats_topk.get(k, (0, 0))
        acc1 = _acc(ok1, tot1)
        acck = _acc(okk, totk)
        if tot1 == 0 and totk == 0:
            continue
        print(f"{k}  R@1={ok1}/{tot1} ({acc1:.2f}%)  R@{top_k}={okk}/{totk} ({acck:.2f}%)")
    return summary


# =============================================================================
# Resolve model paths
# =============================================================================
def _is_model_dir(p: str) -> bool:
    if not p or not os.path.isdir(p):
        return False
    needed = ["config.json", "tokenizer.json"]
    return all(os.path.isfile(os.path.join(p, f)) for f in needed)


def _find_hf_cache_snapshot(repo_id: str) -> Optional[str]:
    try:
        repokey = f"models--{(repo_id or '').replace('/', '--')}"
        hf_home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
        hub_dir = os.path.join(hf_home, "hub", repokey, "snapshots")
        if not os.path.isdir(hub_dir):
            return None
        snaps = [
            os.path.join(hub_dir, d)
            for d in os.listdir(hub_dir)
            if os.path.isdir(os.path.join(hub_dir, d))
        ]
        if not snaps:
            return None
        snaps.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        for p in snaps:
            if _is_model_dir(p):
                return p
        return snaps[0]
    except Exception:
        return None


def resolve_model_path(model_arg: str) -> str:
    if model_arg and os.path.isdir(model_arg) and _is_model_dir(model_arg):
        print(f"[Model] Using local path: {model_arg}")
        return model_arg

    repo_id = model_arg
    base = repo_id.split("/")[-1] if repo_id else None

    env_vars = ["HF_LOCAL_DIR", "MODEL_HOME", "MODELS_DIR", "HF_MODELS_DIR"]
    for ev in env_vars:
        root = os.environ.get(ev)
        if root and base:
            cand = os.path.join(root, base)
            if _is_model_dir(cand):
                print(f"[Model] Using local path via ${ev}: {cand}")
                return cand

    commons = []
    if base:
        commons = [
            os.path.join(os.getcwd(), "models", base),
            os.path.join(os.path.dirname(os.getcwd()), "models", base),
            os.path.join(os.path.expanduser("~"), "models", base),
        ]
    for cand in commons:
        if _is_model_dir(cand):
            print(f"[Model] Using local path (common): {cand}")
            return cand

    snap = _find_hf_cache_snapshot(repo_id)
    if snap and _is_model_dir(snap):
        print(f"[Model] Using HF cached snapshot: {snap}")
        return snap

    print(f"[Model] Fallback to hub repo id: {model_arg}")
    return model_arg


# =============================================================================
# CLI
# =============================================================================
def main():
    global HF_MODEL, HF_DTYPE, _HF_TOK, _HF_MODEL_OBJ

    ap = argparse.ArgumentParser()
    ap.add_argument("--collections", type=str, default="data/collections.json")
    ap.add_argument(
        "--model",
        type=str,
        default=os.environ.get("HF_MODEL", "Qwen/Qwen2.5-14B-Instruct"),
    )
    ap.add_argument(
        "--print-model-path", action="store_true", help="Only print resolved model path and exit"
    )
    sub = ap.add_subparsers(dest="cmd")

    # eval
    ap_eval = sub.add_parser(
        "eval",
        help='Evaluate on JSONL/CSV with fields: query,label[,difficulty]',
    )
    ap_eval.add_argument("--dataset", type=str, default="data/easy.jsonl")
    ap_eval.add_argument("--mode", type=str, default="constrained", choices=["baseline", "constrained"])
    ap_eval.add_argument(
        "--cand-limit",
        type=int,
        default=1000,
        help="Max number of candidates put into prompt",
    )
    ap_eval.add_argument("--beam-size", type=int, default=4)
    ap_eval.add_argument("--top-k", type=int, default=5)
    ap_eval.add_argument("--max-new-tokens", type=int, default=32)
    ap_eval.add_argument("--length-penalty", type=float, default=None)
    ap_eval.add_argument("--early-stopping", action="store_true")
    ap_eval.add_argument("--seed", type=int, default=None)
    ap_eval.add_argument("--tqdm", action="store_true")
    ap_eval.add_argument("--plot-out", type=str, default="runs/baseline.png")
    ap_eval.add_argument("--save-pred", type=str, default="runs/cons.json")
    ap_eval.add_argument("--save-summary", type=str, default="runs/baseline_summary.json")

    # predict
    ap_pred = sub.add_parser("predict", help="Single prediction with [query]")
    ap_pred.add_argument("--query", type=str, required=True)
    ap_pred.add_argument("--mode", type=str, default="constrained", choices=["baseline", "constrained"])
    ap_pred.add_argument("--cand-limit", type=int, default=1000)
    ap_pred.add_argument("--beam-size", type=int, default=10)
    ap_pred.add_argument("--top-k", type=int, default=5)
    ap_pred.add_argument("--max-new-tokens", type=int, default=32)
    ap_pred.add_argument("--length-penalty", type=float, default=None)
    ap_pred.add_argument("--early-stopping", action="store_true")
    ap_pred.add_argument("--seed", type=int, default=None)

    args = ap.parse_args()

    args.model = resolve_model_path(args.model)
    if getattr(args, "print_model_path", False):
        print(args.model)
        sys.exit(0)

    HF_MODEL = args.model
    os.environ["HF_MODEL"] = HF_MODEL
    _HF_TOK = None
    _HF_MODEL_OBJ = None

    if args.cmd is None:
        ap.print_help()
        sys.exit(1)

    if args.cmd == "eval":
        evaluate(
            dataset_path=args.dataset,
            collections_path=args.collections,
            mode=args.mode,
            cand_limit=args.cand_limit,
            beam_size=args.beam_size,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            length_penalty=args.length_penalty,
            early_stopping=args.early_stopping,
            seed=args.seed,
            use_tqdm=args.tqdm,
            plot_out=args.plot_out,
            save_pred=args.save_pred,
            save_summary=args.save_summary,
        )
    elif args.cmd == "predict":
        collections = load_collections(args.collections)
        titles = extract_titles(collections)
        out = pred_one(
            query=args.query,
            all_titles=titles,
            mode=args.mode,
            cand_limit=args.cand_limit,
            beam_size=args.beam_size,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            length_penalty=args.length_penalty,
            early_stopping=args.early_stopping,
            seed=args.seed,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
