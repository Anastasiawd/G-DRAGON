# GeoQA · G-DRAGON Table II 评测代码

本包只含代码、依赖说明与校验文件。评测集、地点候选库、历史预测和模型权重均由外部提供。对应 [论文 Table II](https://arxiv.org/pdf/2605.25646#page=6)。恢复的快照可用于检查当时的推理逻辑，尚未确认论文最终使用的完整配置。

## 代码入口

- `source/eval_20251118.py` 基于 2025-11-18 20:13 的 `eval_.py` 快照，已将本机默认路径改为相对路径。第 205 行构建 ChatML 提示，第 271 行为 Qwen 基线，第 322 行为 Trie 约束解码，第 382 行是统一入口 `pred_one`。
- `qwen.py` 调用上述快照的 `pred_one`，逐行计分并写入新文件，每条查询只计一次。
- `source/GQ.py` 实现先改写查询再约束解码的两阶段流程。原评测器去掉类别前缀并规范化名称，计分规则与完整名称匹配有区别。
- `source/eval_beam.py` 实现 BM25 和 DPR。`gpt4o.py` 沿用历史提示词及解析逻辑，凭据从环境变量读取。
- `replay_easy.py` 是可选的旧预测核对工具，仅当另有本地 `data/easy_oct.jsonl`、`data/easy.jsonl` 和 `data/cons.json` 时使用。

## 使用外部文件

建议 Python 3.10。在本目录执行 `python -m pip install -r requirements.txt`。评测集为 UTF-8 JSONL，每行包含字符串字段 `query` 和 `label`。候选库为 JSON 二维数组，内层对象包含 `name` 字段。Qwen 入口支持用 `--model-dir` 指定本地权重。

```bash
QA=/path/to/queries.jsonl
COLL=/path/to/collections.json
mkdir -p out
python qwen.py --dataset "$QA" --collections "$COLL" --mode constrained --output out/trie.jsonl
python qwen.py --dataset "$QA" --collections "$COLL" --mode baseline --output out/qwen.jsonl
python source/GQ.py --collections "$COLL" --model Qwen/Qwen2.5-14B-Instruct \
  --pipeline --eval "$QA" --topk 5 --beam-size 20 --save-report out/two_stage.json
python source/eval_beam.py --collections "$COLL" --qa-files "$QA" \
  --device cpu --tokenizer char --dpr-variant multiset --topk 10
```

历史 Qwen 默认束宽为 4，最多返回 4 个候选。入口据此报告 R@1、R@4。评估 R@5 时可传 `--beam-size 5` 或更大值，调整束宽可能改变排名。

如需调用 GPT-4o，请先设置 `OPENAI_API_KEY`。以下命令会将查询和候选名称发往所配置的 API，可能产生费用。

```bash
python gpt4o.py --dataset "$QA" --collections "$COLL" --output out/gpt.jsonl
```
