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
        print(f"[TwoStageLocator] 警告: 未找到 {file_path}，使用默认 collections 数据。")
        return default_collections or []
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{file_path} 的数据格式应为 list。")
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
    # 去重保序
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
    return re.sub(r"[\s\-—_]+", "", (s or "").lower())


def _normalize_cn(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").lower())


def _extract_name_suffix(title: str) -> str:
    """
    Extract the portion after the first hyphen-like separator; fall back to the whole string.
    """
    if not title:
        return ""
    clean = title.strip()
    for sep in ("-", "－", "—"):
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


_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

def _cn_num_to_int(token: str) -> Optional[int]:
    token = token.strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token == "十":
        return 10
    if "十" in token:
        left, right = token.split("十", 1)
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


_SPEC_NUM_PAT = re.compile(r"([一二三四五六七八九十两〇零\d]{1,3})\s*(?:号)?\s*(?:楼|栋|舍)")
_SPEC_LETTER_PAT = re.compile(r"\b([A-Z]{1,2}J?|[A-Za-z])\s*(?:楼|栋)?\b")
_NAME_BEFORE_CAT_PAT = re.compile(r"([\u4e00-\u9fa5]{2,8})(?:图书馆|体育馆|实验楼|教学楼)")

def extract_specific_suffix(query: str) -> Optional[str]:
    q = (query or "").strip()
    m = _SPEC_NUM_PAT.search(q)
    if m:
        raw = m.group(1)
        n = _cn_num_to_int(raw)
        if n is not None and 0 < n < 1000:
            return f"{n}号楼"
    m = _SPEC_LETTER_PAT.search(q)
    if m:
        letter = m.group(1).upper()
        return f"{letter}栋"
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
    """
    封装两阶段流程：
      Stage-1: 大模型将口语化 query 归一为“类别[-特异性]”短语（预筛选分类）
      Stage-2: 在 titles Trie 约束下，用 beam search 生成最可能标题

    并提供 Stage-1 准确率评测 evaluate_stage1(...)
    """

    DEFAULT_COT_PROMPT = (
        "你是地点查询归一助手。将用户口语化查询映射为一个规范‘检索短语’以便后续检索。\n"
        "输出 1 个短语：若用户包含特异性（编号/人名/字母栋等），请在‘类别’后紧跟该特异性，不加空格，仅用一个连字符连接，如 宿舍楼-4号楼；否则仅输出类别。\n"
        "短语必须以集合中的某个‘类别’开头：{categories}\n"
        "禁止新增无关词、禁止在开头/结尾加入标点或空格、禁止输出‘地方/哪里/哪儿/附近’等模糊词。\n"
        "示例：‘告诉我宿舍楼4号楼在哪’ → 宿舍楼-4号楼；‘钱伟长图书馆’ → 图书馆-钱伟长。\n"
        "格式：仅一行 <final>短语</final>\n"
        "用户查询: {query}\n"
        "请直接给结果。\n"
    )

    PROMPT_PREFIX_STAGE2 = "【查询】"
    PROMPT_STAGE2 = "\n【仅输出最匹配地点名称（必须与已知名称完全一致，不要输出解释、标点或其它字符）】\n"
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
            raise ValueError("未能从 collections 提取到任何标题 name。")
        self.categories: List[str] = _extract_categories(self.titles)
        self.categories_str: str = "、".join(self.categories[:40])  # 展示时截断
        print(f"[TwoStageLocator] 加载标题数: {len(self.titles)}；类别数: {len(self.categories)}")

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
        print(f"[TwoStageLocator] 加载模型: {self.model_name}")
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

    # ------------- Stage-1: CoT rewrite (分类/归一) -------------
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
        """
        返回一个归一短语：'类别' 或 '类别-特异性'
        若模型未能解析，则回退到基于类别子串或首个类别。
        """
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

        # 验证必须以有效类别开头
        finals = [c for c in finals if any(c.startswith(cat) for cat in self.categories)]

        # 若仅返回类别，尝试拼接 query 中的特异性
        if finals:
            spec = extract_specific_suffix(query)
            if spec and finals[0] in self.categories:
                finals[0] = f"{finals[0]}-{spec}"
            return finals[0]

        # 兜底：看 query 中是否包含类别子串
        fallback = [c for c in self.categories if c in query]
        if fallback:
            return fallback[0]
        # 最后兜底：首个类别
        return self.categories[0] if self.categories else ""

    @staticmethod
    def split_category(phrase: str) -> str:
        """ 从 '类别-特异性' 取 '类别'；若无连字符则返回原文 """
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
        """
        返回 [(title, log_score), ...]，按分数降序。
        """
        self._ensure_model()
        if seed is not None:
            torch.manual_seed(seed)

        # 候选子集过滤：用 rewrite 或原 query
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

        # 去重保留高分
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
        """
        返回:
          {
            "query": raw_query,
            "rewrite": "...",   # Stage-1 输出
            "category": "...",  # 从 rewrite 切分得到
            "beam": [(title, log_score), ...]  # Stage-2 结果
          }
        """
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
                            warnings.warn(f"[TwoStageLocator] 忽略非字典行: {obj!r}")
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
                    raise ValueError(f"{data} 的顶层结构必须是 list 或 dict。")
        else:
            dataset = data

        if not isinstance(dataset, list):
            raise TypeError("data 必须为 list[dict] 或 JSON/JSONL 路径")

        cleaned: List[Dict[str, Any]] = []
        for idx, item in enumerate(dataset):
            if isinstance(item, dict):
                cleaned.append(item)
            else:
                warnings.warn(f"[TwoStageLocator] 忽略 index={idx} 的非字典条目: {item!r}")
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
        """
        评测第一阶段准确率（Top-1）：
          - mode = "category": 仅比较‘类别’是否一致（推荐）
          - mode = "full": 比较完整短语是否一致（'类别[-特异性]'）

        data:
          - JSONL/JSON 路径，或
          - list[{"query": "...", "label": "..."}]
            label 可为 '类别' 或 '类别-特异性'

        其他:
          - return_errors: 是否在返回结果中包含错误列表
          - print_errors: 是否逐条打印错误样例（默认关闭）
          - errors_path: 若提供，则将错误样例写入 JSONL 文件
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

            # 归一 ground-truth
            if mode == "category":
                gt_cmp = self.split_category(gt)
            else:
                gt_cmp = gt

            if normalize:
                gt_cmp_n = _def_norm(gt_cmp)
            else:
                gt_cmp_n = gt_cmp

            # 预测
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
        """
        评测完整两阶段流程的准确率：
          - Top-1: beam[0] 是否命中标注 title
          - Top-K: beam 中前 K 个候选是否包含标注 title

        参数:
          - top_k: 评估 Top-K 命中率（默认 1）
          - normalize: 是否在比较前使用 _def_norm 去除空白/破折号等
          - return_details: 是否返回错误样例的详细信息
          - print_errors: 是否在命中失败时打印 query / 预测（默认关闭）
          - errors_path: 若提供，则将错误样例写入 JSONL 文件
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
    ap.add_argument("--pipeline", action="store_true", help="评估完整 pipeline 的准确率")
    ap.add_argument("--topk", type=int, default=1, help="Pipeline 评估 Top-K 命中数")
    ap.add_argument("--beam-size", type=int, dest="beam_size", default=20, help="Stage-2 beam size")
    ap.add_argument("--max-new-stage1", type=int, dest="max_new_stage1", default=64, help="Stage-1 最大生成 token 数")
    ap.add_argument("--max-new-stage2", type=int, dest="max_new_stage2", default=32, help="Stage-2 最大生成 token 数")
    ap.add_argument("--length-penalty", type=float, dest="length_penalty", default=None, help="Stage-2 length_penalty")
    ap.add_argument("--early-stopping", action="store_true", help="Stage-2 early_stopping")
    ap.add_argument("--print-errors", action="store_true", help="评估时打印预测错误的样例")
    ap.add_argument("--save-report", type=str, default="", help="将评测结果保存为 JSON 文件")
    ap.add_argument("--errors-path", type=str, default="", help="将错误样例保存为 JSON Lines 文件")
    ap.add_argument("--no-details", action="store_true", help="不在评测结果中包含错误详情列表")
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
            print(f"[TwoStageLocator] 评测结果已保存到 {save_path}")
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
        print("用法示例：\n"
              "  python twostage_locator.py --query '钱伟长图书馆在哪'\n")
