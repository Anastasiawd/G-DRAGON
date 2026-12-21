# twostage_locator.py
# -*- coding: utf-8 -*-
import os
import re
import json
import math
import warnings
from typing import List, Dict, Tuple, Optional, Iterable, Callable, Any, Union
from time import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=UserWarning, module=r"transformers\..*")

import torch
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# -----------------------------
# Utilities for IO / collections
# -----------------------------
def load_collections(file_path: str, default_collections: Optional[List[List[Dict]]] = None) -> List[List[Dict]]:
    if not os.path.isfile(file_path):
        print(f"[TwoStageLocator] Missing file {file_path}. Using fallback collections.")
        return default_collections or []
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of collections in {file_path}.")
    return data


def extract_titles(collections: Iterable[Any]) -> List[str]:
    titles: List[str] = []
    for group in collections:
        if isinstance(group, (list, tuple)):
            for item in group:
                if isinstance(item, dict):
                    name = str(item.get("name", "") or "").strip()
                    if name:
                        titles.append(name)
    # Preserve the order of first appearance.
    seen, uniq = set(), []
    for t in titles:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


# -----------------------------
# Text norm helpers
# -----------------------------
def _def_norm(s: str) -> str:
    return re.sub(r"[\s\-\u2014_]+", "", (s or "").lower())


def _normalize_cn(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").lower())


def _extract_name_suffix(title: str) -> str:
    """
    Extract the portion after the first hyphen-like separator; fall back to the whole string.
    """
    if not title:
        return ""
    clean = title.strip()
    for sep in ("-", "\uff0d", "\u2014"):
        if sep in clean:
            return clean.split(sep, 1)[1].strip()
    return clean


# -----------------------------
# Category extraction helpers
# -----------------------------
def _extract_categories(titles: List[str]) -> List[str]:
    seen = set()
    cats: List[str] = []
    for t in titles:
        if "-" in t:
            cat = t.split("-", 1)[0].strip()
            if 1 <= len(cat) <= 12 and cat not in seen:
                seen.add(cat)
                cats.append(cat)
    return cats


# Unicode code points for the numeral variants used in local building names.
_CN_DIGIT = dict(zip("\u96f6\u3007\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d",
                     (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))

def _cn_num_to_int(token: str) -> Optional[int]:
    token = token.strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token == "\u5341":
        return 10
    if "\u5341" in token:
        left, right = token.split("\u5341", 1)
        tens = _CN_DIGIT.get(left, 1 if left == "" else None)
        if tens is None:
            return None
        units = _CN_DIGIT.get(right, 0 if right == "" else None)
        if units is None:
            return None
        return tens * 10 + units
    if len(token) == 1 and token in _CN_DIGIT:
        return _CN_DIGIT[token]
    return None


# Parse building numbers, block letters, and names preceding a facility type.
_SPEC_NUM_PAT = re.compile(
    r"([\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u4e24\u3007\u96f6\d]{1,3})"
    r"\s*(?:\u53f7)?\s*(?:\u697c|\u680b|\u820d)"
)
_SPEC_LETTER_PAT = re.compile(r"\b([A-Z]{1,2}J?|[A-Za-z])\s*(?:\u697c|\u680b)?\b")
_NAME_BEFORE_CAT_PAT = re.compile(r"([\u4e00-\u9fa5]{2,8})(?:\u56fe\u4e66\u9986|\u4f53\u80b2\u9986|\u5b9e\u9a8c\u697c|\u6559\u5b66\u697c)")

def extract_specific_suffix(query: str) -> Optional[str]:
    q = (query or "").strip()
    if not re.search(r"[\u4e00-\u9fff]", q):
        # English queries can use an explicit identifier such as "Building B".
        match = re.search(r"\b(?:building|block|dorm(?:itory)?)\s+([A-Za-z]{1,2}|\d{1,3})\b", q, re.I)
        return match.group(1).upper() if match else None
    m = _SPEC_NUM_PAT.search(q)
    if m:
        raw = m.group(1)
        n = _cn_num_to_int(raw)
        if n is not None and 0 < n < 1000:
            return f"{n}\u53f7\u697c"
    m = _SPEC_LETTER_PAT.search(q)
    if m:
        letter = m.group(1).upper()
        return f"{letter}\u680b"
    m = _NAME_BEFORE_CAT_PAT.search(q)
    if m:
        return m.group(1)
    return None


# -----------------------------
# Token Trie
# -----------------------------
TRIE_END = -1
TokenTrie = Dict[int, "TokenTrie"]

def tokenize_titles(titles: Iterable[str], tok: AutoTokenizer) -> List[List[int]]:
    return [tok.encode(t, add_special_tokens=False) for t in titles]

def build_token_trie(tokenized_titles: Iterable[List[int]]) -> TokenTrie:
    root: TokenTrie = {}
    for token_ids in tokenized_titles:
        node = root
        for tid in token_ids:
            if tid not in node:
                node[tid] = {}
            node = node[tid]
        node.setdefault(TRIE_END, {})
    return root


# -----------------------------
# Main Class
# -----------------------------
class TwoStageLocator:
    """Rewrite a location query and rank names with trie-constrained beam search."""

    DEFAULT_COT_PROMPT = (
        "Rewrite the user query as a single location search phrase.\n"
        "Start with one of these categories and keep its exact spelling.\n{categories}\n"
        "If the query specifies a building number, letter, or proper name, append it "
        "to the category with one hyphen. Otherwise, return only the category.\n"
        "For example, a request for dormitory 4 could yield Dormitory-4.\n"
        "Omit vague words such as 'nearby'. Do not add unrelated details.\n"
        "Wrap the phrase in <final> and </final> on one line.\n"
        "User query\n{query}\n"
    )

    PROMPT_PREFIX_STAGE2 = "Query\n"
    PROMPT_STAGE2 = "\nReturn only the exact location name that best matches the query.\n"
    PROMPT_SUFFIX_STAGE2 = ""

    def __init__(
        self,
        collections_path: str = "data/collections.json",
        default_collections: Optional[List[List[Dict]]] = None,
        model_name: str = None,
        dtype: str = "auto",
        device_map: str = "auto",
        cot_prompt: Optional[str] = None,
    ):
        # ----- data -----
        self.collections = load_collections(collections_path, default_collections)
        self.titles: List[str] = extract_titles(self.collections)
        if not self.titles:
            raise ValueError("The collection contains no location names.")
        self.categories: List[str] = _extract_categories(self.titles)
        self.categories_str = ", ".join(self.categories[:40])
        print(f"[TwoStageLocator] Loaded {len(self.titles)} names in {len(self.categories)} categories.")

        # ----- hf model -----
        self.model_name = model_name or os.environ.get("HF_MODEL", "Qwen/Qwen2-7B-Instruct")
        self.dtype = self._parse_dtype(dtype)
        self.device_map = device_map

        self._tok: Optional[AutoTokenizer] = None
        self._mdl: Optional[AutoModelForCausalLM] = None

        # ----- prompts -----
        self.cot_prompt = cot_prompt or self.DEFAULT_COT_PROMPT

    # ------------- HF model -------------
    @staticmethod
    def _parse_dtype(s: str) -> torch.dtype:
        s = (s or "auto").lower()
        if s == "auto":
            return torch.float16 if torch.cuda.is_available() else torch.float32
        mapping = {
            "float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
            "float32": torch.float32, "fp32": torch.float32,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        }
        return mapping.get(s, torch.float32)

    def _ensure_model(self):
        if self._tok is not None and self._mdl is not None:
            return
        print(f"[TwoStageLocator] Loading model {self.model_name}")
        self._tok = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self._mdl = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map=self.device_map,
        )
        # ensure eos/pad
        if self._tok.eos_token_id is None:
            for tok_str in ("</s>", "<|endoftext|>"):
                tid = self._tok.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid != self._tok.unk_token_id:
                    self._tok.eos_token = tok_str
                    break
        if self._mdl.config.eos_token_id is None:
            self._mdl.config.eos_token_id = self._tok.eos_token_id
        if self._mdl.config.pad_token_id is None:
            self._mdl.config.pad_token_id = self._mdl.config.eos_token_id

    def _main_device(self) -> torch.device:
        assert self._mdl is not None
        if hasattr(self._mdl, "hf_device_map") and isinstance(self._mdl.hf_device_map, dict):
            for dev_str in self._mdl.hf_device_map.values():
                if isinstance(dev_str, str) and dev_str not in ("cpu", "disk", "meta"):
                    return torch.device("cuda" if dev_str == "cuda" else dev_str)
        try:
            return next(self._mdl.parameters()).device
        except Exception:
            return torch.device("cpu")

    # Stage 1. Extract the category and any identifying details.
    _final_pat = re.compile(r"<final>(.*?)</final>")

    @classmethod
    def _parse_final_rewrites(cls, text: str) -> List[str]:
        rewrites = []
        for m in cls._final_pat.finditer(text):
            cand = m.group(1).strip()
            if cand and cand not in rewrites:
                rewrites.append(cand)
        return rewrites

    def stage1_rewrite(self, query: str, *, max_new_tokens: int = 64, seed: Optional[int] = None) -> str:
        """Return a category and optional identifier, falling back to a known category."""
        self._ensure_model()
        if seed is not None:
            torch.manual_seed(seed)

        prompt = self.cot_prompt.format(query=query.strip(), categories=self.categories_str)
        inputs = self._tok(prompt, return_tensors="pt").to(self._main_device())

        with torch.inference_mode():
            gen = self._mdl.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=self._tok.eos_token_id,
                pad_token_id=self._tok.pad_token_id,
            )
        text = self._tok.decode(gen[0], skip_special_tokens=True)
        finals = self._parse_final_rewrites(text)

        # Accept only rewrites that begin with a known category.
        finals = [c for c in finals if any(c.startswith(cat) for cat in self.categories)]

        # Recover a missing building identifier from the query when possible.
        if finals:
            spec = extract_specific_suffix(query)
            if spec and finals[0] in self.categories:
                finals[0] = f"{finals[0]}-{spec}"
            return finals[0]

        # Fall back to a category mentioned in the query.
        fallback = [c for c in self.categories if c in query]
        if fallback:
            return fallback[0]
        return self.categories[0] if self.categories else ""

    @staticmethod
    def split_category(phrase: str) -> str:
        """Return the text before the first hyphen."""
        if not phrase:
            return phrase
        return phrase.split("-", 1)[0].strip()

    # ------------- Stage-2: Trie + Beam Search -------------
    def _build_stage2_prompt(self, query: str) -> str:
        q = (query or "").strip()
        return f"{self.PROMPT_PREFIX_STAGE2}{q}{self.PROMPT_STAGE2}{self.PROMPT_SUFFIX_STAGE2}"

    @staticmethod
    def select_candidates_by_query(query: str, titles: List[str]) -> List[str]:
        q = (query or "").strip()
        if not q:
            return titles
        qn = _def_norm(q)
        kept = [t for t in titles if qn in _def_norm(t)]
        return kept or titles

    @staticmethod
    def _make_prefix_allowed_tokens_fn(
        trie: TokenTrie, tokenizer: AutoTokenizer, prompt_length: int
    ) -> Callable[[int, torch.Tensor], List[int]]:
        def _fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
            generated = input_ids.tolist()
            bos_id = getattr(tokenizer, "bos_token_id", None)
            if generated and bos_id is not None and generated[0] == bos_id:
                generated = generated[1:]
            if len(generated) < prompt_length:
                return list(range(tokenizer.vocab_size))
            if len(generated) == prompt_length:
                allowed = [tid for tid in trie.keys() if tid != TRIE_END]
                return allowed or [tokenizer.eos_token_id]
            node = trie
            for tid in generated[prompt_length:]:
                if tid not in node:
                    return [tokenizer.eos_token_id]
                node = node[tid]
            if TRIE_END in node and len(node) == 1:
                return [tokenizer.eos_token_id]
            allowed = [tid for tid in node.keys() if tid != TRIE_END]
            return allowed or [tokenizer.eos_token_id]
        return _fn

    def stage2_beam_search(
        self,
        rewrite_or_query: str,
        *,
        beam_size: int = 20,
        top_k: int = 5,
        max_new_tokens: int = 32,
        length_penalty: Optional[float] = None,
        early_stopping: Optional[bool] = None,
        seed: Optional[int] = None,
        use_rewrite_for_filter: bool = True,
    ) -> List[Tuple[str, float]]:
        """Return title and log score pairs in descending score order."""
        self._ensure_model()
        if seed is not None:
            torch.manual_seed(seed)

        # Filter the candidate list before building the trie.
        filter_text = rewrite_or_query if use_rewrite_for_filter else rewrite_or_query
        candidates = self.select_candidates_by_query(filter_text, self.titles)

        # Trie
        tokenized_titles = tokenize_titles(candidates, self._tok)
        trie = build_token_trie(tokenized_titles)

        # Prompt
        prompt = self._build_stage2_prompt(rewrite_or_query)
        enc = self._tok(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_len = enc["input_ids"].shape[1]
        enc = {k: v.to(self._main_device()) for k, v in enc.items()}

        prefix_fn = self._make_prefix_allowed_tokens_fn(trie, self._tok, prompt_len)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            num_beams=beam_size,
            num_return_sequences=beam_size,
            do_sample=False,
            eos_token_id=self._tok.eos_token_id,
            pad_token_id=self._tok.pad_token_id,
            output_scores=True,
            return_dict_in_generate=True,
            prefix_allowed_tokens_fn=prefix_fn,
        )
        if length_penalty is not None:
            gen_kwargs["length_penalty"] = float(length_penalty)
        if early_stopping is not None:
            gen_kwargs["early_stopping"] = bool(early_stopping)

        with torch.inference_mode():
            out = self._mdl.generate(**enc, **gen_kwargs)

        seqs = out.sequences
        scores = out.sequences_scores.tolist()

        results = []
        for seq, s in zip(seqs, scores):
            gen_ids = seq[prompt_len:]
            gen_text = self._tok.decode(gen_ids, skip_special_tokens=True).strip()
            results.append((gen_text, float(s)))

        # Keep the best score for each title.
        best = {}
        for t, s in results:
            if t not in best or s > best[t]:
                best[t] = s
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
        k = max(1, min(top_k, len(ranked), beam_size))
        return ranked[:k]

    # ------------- Pipeline -------------
    def run_pipeline(
        self,
        raw_query: str,
        *,
        seed: Optional[int] = None,
        beam_size: int = 20,
        top_k: int = 5,
        max_new_tokens_stage1: int = 64,
        max_new_tokens_stage2: int = 32,
        length_penalty: Optional[float] = None,
        early_stopping: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Return the input, its rewrite, the inferred category, and the ranked beam."""
        rw = self.stage1_rewrite(raw_query, max_new_tokens=max_new_tokens_stage1, seed=seed)
        cat = self.split_category(rw)
        time3 = time()
        beam = self.stage2_beam_search(
            rw,
            beam_size=beam_size,
            top_k=top_k,
            max_new_tokens=max_new_tokens_stage2,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            seed=seed,
        )
        time4 = time()

        print(time4 - time3)
        return {"query": raw_query, "rewrite": rw, "category": cat, "beam": beam}

    # ------------- Evaluation Helpers -------------
    @staticmethod
    def _load_dataset(
        data: Union[str, List[Dict[str, Any]]],
        *,
        query_key: str,
        label_key: str,
    ) -> List[Dict[str, Any]]:
        if isinstance(data, str):
            if not os.path.isfile(data):
                raise FileNotFoundError(data)
            if data.endswith(".jsonl"):
                rows: List[Dict[str, Any]] = []
                with open(data, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
                        else:
                            warnings.warn(f"Skipping a non-object record {obj!r}")
                dataset = rows
            else:
                with open(data, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, list):
                    dataset = obj
                elif isinstance(obj, dict):
                    candidates = obj.get("data") or obj.get("rows") or obj.get("items") or obj.get("examples") or []
                    dataset = candidates if isinstance(candidates, list) else []
                else:
                    raise ValueError(f"Expected a list or object in {data}.")
        else:
            dataset = data

        if not isinstance(dataset, list):
            raise TypeError("Pass a list of records or a JSON/JSONL file path.")

        cleaned: List[Dict[str, Any]] = []
        for idx, item in enumerate(dataset):
            if isinstance(item, dict):
                cleaned.append(item)
            else:
                warnings.warn(f"Skipping non-object record {idx} ({item!r})")
        return cleaned

    # ------------- Stage-1 Evaluation -------------
    def evaluate_stage1(
        self,
        data: Union[str, List[Dict[str, Any]]],
        *,
        query_key: str = "query",
        label_key: str = "label",
        mode: str = "category",
        normalize: bool = True,
        max_new_tokens_stage1: int = 64,
        seed: Optional[int] = None,
        return_errors: bool = True,
        print_errors: bool = False,
        errors_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate the category or full rewrite against labels in a file or record list.

        Errors can be included in the report, printed, or saved as JSON Lines.
        """
        dataset = self._load_dataset(data, query_key=query_key, label_key=label_key)

        n, correct = 0, 0
        errors: List[Dict[str, Any]] = []
        per_class_total: Dict[str, int] = {}
        per_class_correct: Dict[str, int] = {}
        collect_errors = return_errors or print_errors or bool(errors_path)

        for item in tqdm(dataset):
            q = str(item.get(query_key, "")).strip()
            gt = str(item.get(label_key, "")).strip()
            if not q or not gt:
                continue

            # Normalize the reference label.
            if mode == "category":
                gt_cmp = self.split_category(gt)
            else:
                gt_cmp = gt

            if normalize:
                gt_cmp_n = _def_norm(gt_cmp)
            else:
                gt_cmp_n = gt_cmp

            pred_phrase = self.stage1_rewrite(q, max_new_tokens=max_new_tokens_stage1, seed=seed)
            pred_cmp = self.split_category(pred_phrase) if mode == "category" else pred_phrase
            pred_cmp_n = _def_norm(pred_cmp) if normalize else pred_cmp

            n += 1
            per_class_total[gt_cmp] = per_class_total.get(gt_cmp, 0) + 1

            if pred_cmp_n == gt_cmp_n:
                correct += 1
                per_class_correct[gt_cmp] = per_class_correct.get(gt_cmp, 0) + 1
            else:
                if collect_errors:
                    detail = {
                        "query": q,
                        "gt": gt,
                        "gt_cmp": gt_cmp,
                        "pred_phrase": pred_phrase,
                        "pred_cmp": pred_cmp,
                    }
                    if return_errors or errors_path:
                        errors.append(detail)
                    if print_errors:
                        print(f"[Stage1Eval] query: {q}")
                        print(f"[Stage1Eval] gt: {gt}")
                        print(f"[Stage1Eval] pred_phrase: {pred_phrase}")

        acc = correct / n if n else 0.0
        per_class_acc = {
            c: (per_class_correct.get(c, 0) / per_class_total.get(c, 1))
            for c in per_class_total.keys()
        }

        report = {
            "samples": n,
            "correct": correct,
            "accuracy": acc,
            "mode": mode,
            "normalize": normalize,
            "per_class": {
                "total": per_class_total,
                "correct": per_class_correct,
                "accuracy": per_class_acc,
            }
        }
        if return_errors:
            report["errors"] = errors
        if errors_path and errors:
            os.makedirs(os.path.dirname(errors_path), exist_ok=True) if os.path.dirname(errors_path) else None
            with open(errors_path, "w", encoding="utf-8") as fw:
                for err in errors:
                    fw.write(json.dumps(err, ensure_ascii=False))
                    fw.write("\n")
        return report

    def evaluate_pipeline(
        self,
        data: Union[str, List[Dict[str, Any]]],
        *,
        query_key: str = "query",
        label_key: str = "label",
        max_new_tokens_stage1: int = 64,
        max_new_tokens_stage2: int = 32,
        beam_size: int = 20,
        top_k: int = 1,
        length_penalty: Optional[float] = None,
        early_stopping: Optional[bool] = None,
        normalize: bool = True,
        seed: Optional[int] = None,
        return_details: bool = True,
        print_errors: bool = False,
        errors_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute top-1 and top-k accuracy on the name after the category prefix.

        With normalization enabled, ignore whitespace, case, and separators.
        """
        dataset = self._load_dataset(data, query_key=query_key, label_key=label_key)
        k_eval = max(1, int(top_k))

        total = 0
        top1_hits = 0
        topk_hits = 0
        errors: List[Dict[str, Any]] = []
        collect_errors = return_details or print_errors or bool(errors_path)

        for item in tqdm(dataset):
            time1 = time()
            q = str(item.get(query_key, "")).strip()
            gt = str(item.get(label_key, "")).strip()
            if not q or not gt:
                continue

            gt_name = _extract_name_suffix(gt)
            gt_cmp = _def_norm(gt_name) if normalize else gt_name

            out = self.run_pipeline(
                q,
                seed=seed,
                beam_size=beam_size,
                top_k=k_eval,
                max_new_tokens_stage1=max_new_tokens_stage1,
                max_new_tokens_stage2=max_new_tokens_stage2,
                length_penalty=length_penalty,
                early_stopping=early_stopping,
            )

            beam = out.get("beam") or []
            titles = [t for t, _ in beam]
            titles_names = [_extract_name_suffix(t) for t in titles]
            titles_cmp = [_def_norm(name) if normalize else name for name in titles_names]

            time2 = time()
            print(time2 - time1)

            top1_match = bool(titles_cmp) and titles_cmp[0] == gt_cmp
            topk_match = any(t == gt_cmp for t in titles_cmp[:k_eval])

            total += 1
            if top1_match:
                top1_hits += 1
            if topk_match:
                topk_hits += 1

            if collect_errors and not top1_match:
                detail = {
                    "query": q,
                    "ground_truth": gt,
                    "rewrite": out.get("rewrite", ""),
                    "category": out.get("category", ""),
                    "beam": [{"title": t, "score": s} for t, s in beam],
                    "topk_hit": topk_match,
                }
                if print_errors:
                    print(f"[PipelineEval] query: {q}")
                    print(f"[PipelineEval] gt: {gt}")
                    print(f"[PipelineEval] rewrite: {detail['rewrite']}")
                    print(f"[PipelineEval] beam: {titles}")
                    print(f"[PipelineEval] topk_hit: {topk_match}")
                if return_details or errors_path:
                    errors.append(detail)

        report = {
            "samples": total,
            "top1_correct": top1_hits,
            "top1_accuracy": (top1_hits / total) if total else 0.0,
            "topk": k_eval,
            "topk_correct": topk_hits,
            "topk_accuracy": (topk_hits / total) if total else 0.0,
            "normalize": normalize,
            "beam_size": beam_size,
        }
        if return_details:
            report["errors"] = errors
        if errors_path and errors:
            os.makedirs(os.path.dirname(errors_path), exist_ok=True) if os.path.dirname(errors_path) else None
            with open(errors_path, "w", encoding="utf-8") as fw:
                for err in errors:
                    fw.write(json.dumps(err, ensure_ascii=False))
                    fw.write("\n")
        return report


# -----------------------------
# Minimal CLI usage
# -----------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--collections", type=str, default="data/collections.json")
    ap.add_argument("--model", type=str, default=os.environ.get("HF_MODEL", "Qwen/Qwen2.5-14B-Instruct"))
    ap.add_argument("--dtype", type=str, default="auto")
    ap.add_argument("--device_map", type=str, default="auto")
    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--eval", type=str, default="")  # JSON/JSONL path
    ap.add_argument("--mode", type=str, default="category", choices=["category", "full"])
    ap.add_argument("--pipeline", action="store_true", help="Evaluate both stages")
    ap.add_argument("--topk", type=int, default=1, help="Number of ranked names to evaluate")
    ap.add_argument("--beam-size", type=int, dest="beam_size", default=20, help="Stage-2 beam size")
    ap.add_argument("--max-new-stage1", type=int, dest="max_new_stage1", default=64, help="Token limit for rewriting")
    ap.add_argument("--max-new-stage2", type=int, dest="max_new_stage2", default=32, help="Token limit for retrieval")
    ap.add_argument("--length-penalty", type=float, dest="length_penalty", default=None, help="Stage-2 length_penalty")
    ap.add_argument("--early-stopping", action="store_true", help="Stage-2 early_stopping")
    ap.add_argument("--print-errors", action="store_true", help="Print failed queries")
    ap.add_argument("--save-report", type=str, default="", help="Write a JSON report to this path")
    ap.add_argument("--errors-path", type=str, default="", help="Write failed queries as JSON Lines")
    ap.add_argument("--no-details", action="store_true", help="Omit individual errors from the report")
    args = ap.parse_args()

    locator = TwoStageLocator(
        collections_path=args.collections,
        model_name=args.model,
        dtype=args.dtype,
        device_map=args.device_map,
    )

    if args.eval:
        return_errors = not args.no_details
        errors_path = args.errors_path or None
        if args.pipeline:
            rep = locator.evaluate_pipeline(
                args.eval,
                top_k=args.topk,
                beam_size=args.beam_size,
                max_new_tokens_stage1=args.max_new_stage1,
                max_new_tokens_stage2=args.max_new_stage2,
                length_penalty=args.length_penalty,
                early_stopping=args.early_stopping,
                print_errors=args.print_errors,
                return_details=return_errors,
                errors_path=errors_path,
            )
            summary = (
                f"Pipeline Top-1: {rep.get('top1_accuracy', 0.0):.4f} "
                f"({rep.get('top1_correct', 0)}/{rep.get('samples', 0)}), "
                f"Top-{rep.get('topk', 1)}: {rep.get('topk_accuracy', 0.0):.4f}"
            )
        else:
            rep = locator.evaluate_stage1(
                args.eval,
                mode=args.mode,
                max_new_tokens_stage1=args.max_new_stage1,
                return_errors=return_errors,
                print_errors=args.print_errors,
                errors_path=errors_path,
            )
            summary = (
                f"Stage-1 accuracy: {rep.get('accuracy', 0.0):.4f} "
                f"({rep.get('correct', 0)}/{rep.get('samples', 0)})"
            )

        print(summary)
        if args.save_report:
            save_path = args.save_report
            os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
            with open(save_path, "w", encoding="utf-8") as fw:
                json.dump(rep, fw, ensure_ascii=False, indent=2)
            print(f"[TwoStageLocator] Saved report to {save_path}")
        else:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.query:
        out = locator.run_pipeline(
            args.query,
            beam_size=args.beam_size,
            top_k=max(1, args.topk),
            max_new_tokens_stage1=args.max_new_stage1,
            max_new_tokens_stage2=args.max_new_stage2,
            length_penalty=args.length_penalty,
            early_stopping=args.early_stopping,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        ap.print_help()
