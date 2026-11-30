"""
指标评估模块
包含 benchmark 评估流水线 + 所有相似度/语义匹配指标计算
"""

import csv
import os
import re
import time
import shutil
import threading

import numpy as np
import pandas as pd
import requests
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from config import doubao_config
from utils.answer_clean import clean_answer, clean_enabled

# ====================== 线程安全 ======================
LOCK = threading.Lock()

# ====================== 语义匹配 API 配置 ======================
# ⚠️ 判题模型可换（2026-09-21）：doubao-1-5-lite 端点配额耗尽后改为
#    doubao-seed-2-0-mini 判题（用户拍板）。**换裁判会改变 correct 口径**，
#    所以换模型时必须整族重判（同一张对比表内不能混用两个裁判），
#    且该批结果与换之前的结果不可直接比较。
#
# 2026-09-27：支持把裁判切到 10.200.32.5 上的 qwen3.8-27B（用户要求先量化影响再决定）。
#   端点/key/模型/关思考方式 均可由环境变量覆盖；**不设变量时行为与改前完全一致**。
#     SEMANTIC_API_ENDPOINT   默认 doubao_config.API_ENDPOINT
#     SEMANTIC_API_KEY        默认 doubao_config.API_KEY
#     SEMANTIC_MODEL_NAME     默认 doubao-seed-2-0-mini-260428
#     SEMANTIC_THINKING_STYLE 默认 "doubao"（传 {"thinking":{"type":"disabled"}}）；
#                             切 qwen3.8 时设为 "qwen"（改传 chat_template_kwargs.enable_thinking=false）
SEMANTIC_API_KEY = os.environ.get("SEMANTIC_API_KEY", "EMPTY")
SEMANTIC_API_ENDPOINT = os.environ.get(
    "SEMANTIC_API_ENDPOINT", "http://10.200.32.5:8890/v1/chat/completions")
SEMANTIC_MODEL_NAME = os.environ.get("SEMANTIC_MODEL_NAME", "qwen3.8-27b")
def _as_chat_url(e):
    """补全 /chat/completions（model.yml 里存的是 base_url，判题是直接 POST 完整 URL）。"""
    e = str(e).strip().rstrip('/')
    return e if e.endswith('/chat/completions') else e + '/chat/completions'


# 多实例轮询：同一个模型在 Ascend 上可起多份实例（如 8890 / 8908），把判题请求轮转
# 过去即可近线性提吞吐。
# ⚠️ 轮询发生在**每次重试**上：某个实例挂了时，下一次重试自动打到另一个实例，天然故障转移，
#    避免一个实例掉线就把整列判成 nan/占位。
# 端点来源优先级：env SEMANTIC_API_ENDPOINTS > model.yml 的 qwen38-27b_api_endpoints
# （仅当判题确实指向 qwen38 池子里某个端点时才采用，避免判题换成别的模型时误用该清单）
# > 单个 SEMANTIC_API_ENDPOINT。三者取不到多实例时行为与改前完全一致。
def _resolve_semantic_endpoints():
    from utils.endpoint_health import filter_alive, probe_endpoint

    env_eps = os.environ.get("SEMANTIC_API_ENDPOINTS", "").strip()
    eps, src = [], "?"  # src 仅用于日志；eps 为空时直接返回单端点，不会用到它
    if env_eps:
        eps = [_as_chat_url(e) for e in env_eps.split(",") if e.strip()]
        src = "env"
    else:
        try:
            from utils.config_handler import model_conf
            pool = [_as_chat_url(e) for e in (model_conf.get('qwen38-27b_api_endpoints') or [])]
            if pool and _as_chat_url(SEMANTIC_API_ENDPOINT) in pool:
                eps, src = pool, "model.yml"
        except Exception as e:  # noqa: BLE001 — 配置读不到不算错，退回单端点
            print(f"[判题] 读取多实例配置失败，退回单端点：{e}")
    if not eps:
        return [SEMANTIC_API_ENDPOINT]
    # 踢掉还没起好的实例（vLLM 加载 27B 要 5~15 分钟，配置里先写上也不会误撞）
    alive = filter_alive(eps, label="判题")
    if len(alive) > 1:
        print(f"[判题] 端点轮询（{src}）: {alive}")
    elif not probe_endpoint(alive[0]):
        print(f"[判题] ⚠️ 端点当前不可达，仍按原样尝试: {alive[0]}")
    return alive


SEMANTIC_API_ENDPOINTS = _resolve_semantic_endpoints()
_sem_rr = 0
_sem_inflight = [0] * len(SEMANTIC_API_ENDPOINTS)


def _next_semantic_endpoint():
    """取在飞请求最少的判题端点（并列时轮询打破），并记为在飞。

    ⚠️ 为什么不是朴素轮询：8890 是别人部署的实例、长期满载（6~15s/请求），
    8908 是本项目新起的、空闲（0.5s）。等权轮询会把一半判题喂给慢实例。
    调用方必须在请求结束后调 _release_semantic_endpoint()。
    """
    global _sem_rr
    with LOCK:
        n = len(SEMANTIC_API_ENDPOINTS)
        i = min(range(n), key=lambda k: (_sem_inflight[k], (k - _sem_rr) % n))
        _sem_inflight[i] += 1
        _sem_rr = (i + 1) % n
        return SEMANTIC_API_ENDPOINTS[i]


def _release_semantic_endpoint(url):
    with LOCK:
        if url in SEMANTIC_API_ENDPOINTS:
            i = SEMANTIC_API_ENDPOINTS.index(url)
            _sem_inflight[i] = max(0, _sem_inflight[i] - 1)
SEMANTIC_THINKING_STYLE = os.environ.get("SEMANTIC_THINKING_STYLE", "qwen")
SEMANTIC_API_TIMEOUT = 30
SEMANTIC_API_TEMPERATURE = 0.7

# ---- 限流重试（2026-09-21 新增）----
# 背景：ARK 的 doubao 端点有 RPM 上限，判题每行都要调一次。并发一高就持续返回
#   429 RateLimitExceeded.EndpointRPMExceeded。
# 原实现**没有任何重试**，429 直接返回 nan；nan 会被下游 analyzer.dropna() 排除，
# 于是 correct 列整列落空且**不报错**——cosine/ROUGE 是本地算的照常有值，
# 所以这个故障极易漏看（实测 24 个 _post 消融任务 12 万行的 correct 全部为空）。
# 现在对 429 与 5xx 做指数退避重试（带随机抖动，避免多线程同步重打）。
SEMANTIC_API_MAX_RETRIES = int(os.environ.get("SEMANTIC_API_MAX_RETRIES", 6))
SEMANTIC_API_RETRY_BASE = float(os.environ.get("SEMANTIC_API_RETRY_BASE", 1.5))

SEMANTIC_SYSTEM_PROMPT = "你是一个语义匹配判断助手，仅返回1或0，不解释原因"
SEMANTIC_PROMPT_TEMPLATE = """
Question: {question}
Ground Truth Answer: {answer}
Predicted Answer: {predicted}
Does the predicted answer match the ground truth? Answer 1 for match and 0 for not match. 
Use semantic meaning not exact match. Synonyms are also treated as a match, e.g., football and soccer, 
playground and ground track field, building and rooftop, pond and swimming pool. Do not explain the reason.
""".strip()


# ====================== 语义匹配 API 调用 ======================
def _parse_verdict(content: str):
    """把判题模型返回的文本严格解析为 '1' / '0'，解析不出返回 None。

    ⚠️ 绝不做子串猜测。旧实现 `"1" if "1" in message_content else ("0" if "0" in ...)`
    会把 '10' / '1.0' / '答案不匹配 (0 分，满分 1)' / '准确率 100%' 等一律判为匹配，
    **静默抬高正确率**（与 agent/rag/membership/llm_judge.py 同款缺陷）。

    只接受两种形态：(a) 整串就是 "0"/"1"；
    (b) 短串（≤12 字符）中只出现一个数字且该数字为 0/1（如 "(1)"、"答案：1"）。
    其余一律 None —— 判定未成功，不得默认成 '0'（会把失败记成不匹配、低估正确率）
    也不得默认成 '1'（抬高正确率）。
    """
    content = (content or "").strip()
    if content in ("0", "1"):
        return content
    nums = re.findall(r"\d+", content)
    if len(content) <= 12 and len(nums) == 1 and nums[0] in ("0", "1"):
        return nums[0]
    return None


def call_chat_api(question: str, answer: str, predicted: str):
    """
    调用豆包 API 判断预测答案是否与标准答案语义匹配

    Returns:
        '1'（匹配）/ '0'（不匹配）/ numpy.nan（**判定未成功**：调用失败或响应不可解析）。
        nan 与 '0' 语义不同——'0' 是"明确不匹配"，nan 是"没判出来"。
        下游 benchmark/core/analyzer.py 对 correct 列先 dropna() 再 astype(int)，
        因此 nan 行会被排除出统计，而不是被当成"回答错误"计入分母。
    """
    formatted_prompt = SEMANTIC_PROMPT_TEMPLATE.format(
        question=question, answer=answer, predicted=predicted
    )

    data = {
        "model": SEMANTIC_MODEL_NAME,
        "temperature": float(SEMANTIC_API_TEMPERATURE),
        "messages": [
            {"role": "system", "content": SEMANTIC_SYSTEM_PROMPT},
            {"role": "user", "content": formatted_prompt}
        ],
        # 关思考方式随服务端而异：ARK 的 doubao 用 thinking 字段；
        # vLLM 上的 Qwen3.x 用 chat_template_kwargs.enable_thinking。
        "thinking": {"type": "disabled"},
    }
    if SEMANTIC_THINKING_STYLE == "qwen":
        data.pop("thinking", None)
        data["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {SEMANTIC_API_KEY}"
    }

    import random
    last_status = None
    for attempt in range(SEMANTIC_API_MAX_RETRIES + 1):
        url = _next_semantic_endpoint()
        try:
            response = requests.post(
                url, json=data, headers=headers, timeout=SEMANTIC_API_TIMEOUT
            )
        except Exception as e:
            # ⚠️ 必须捕获**所有**异常（不只 RequestException）：判题调用任何失败都只能返回
            # nan（判定未成功），不能把异常抛给上层或记成 '0'（会污染 correct 分母）。
            # tests/test_eval_metric_integrity.py::test_benchmarker_judge_failure_returns_nan
            # 明确覆盖"post 不可调用 / 响应无 choices"等形态。
            # 连接层异常（超时/断连）同样退避重试
            if attempt < SEMANTIC_API_MAX_RETRIES:
                time.sleep(SEMANTIC_API_RETRY_BASE * (2 ** attempt) + random.uniform(0, 0.5))
                continue
            with LOCK:
                print(f"API 请求异常（已重试 {attempt} 次，记为无效 nan）：{e}")
            return np.nan
        finally:
            # 必须在每次尝试后归还，否则在飞计数只增不减，负载均衡会失效
            _release_semantic_endpoint(url)

        if response.status_code == 200:
            break
        if response.status_code in (429, 500, 502, 503, 504) and attempt < SEMANTIC_API_MAX_RETRIES:
            last_status = response.status_code
            time.sleep(SEMANTIC_API_RETRY_BASE * (2 ** attempt) + random.uniform(0, 0.5))
            continue
        with LOCK:
            print(f"API 调用失败，状态码：{response.status_code}"
                  + (f"（已重试 {attempt} 次）" if attempt else ""))
            print(f"错误信息：{response.text[:300]}")
        return np.nan
    if last_status is not None and response.status_code != 200:
        with LOCK:
            print(f"API 限流重试耗尽（末次状态码 {response.status_code}），记为无效 nan")
        return np.nan

    # 走到这里 response.status_code 必为 200（上面的重试循环保证了）
    try:
        result = response.json()
        if 'choices' in result and len(result['choices']) > 0:
            message_content = result['choices'][0].get('message', {}).get('content', '')
            verdict = _parse_verdict(message_content)
            if verdict is None:
                with LOCK:
                    print(f"[WARN] 语义判断返回无法解析，记为无效(nan)不参与统计: "
                          f"{str(message_content)[:100]!r}")
            return verdict if verdict is not None else np.nan
        with LOCK:
            print(f"API 返回无有效内容（记为无效 nan）：{result}")
        return np.nan

    except Exception as e:
        with LOCK:
            print(f"处理 API 响应时发生错误（记为无效 nan）：{e}")
        return np.nan


# ====================== 相似度指标计算 ======================
def calculate_cosine_similarity(text1: str, text2: str) -> float:
    """计算两个文本的语义余弦相似度（嵌入向量）

    原实现为 TF-IDF 词法重叠（n-gram 精确匹配），同义改写即归零——
    这是"正确率 85%+ 但 cosine 均值仅 0.11"的根因。嵌入向量衡量真实
    语义相似度：实测同数据均值 0.11 → 0.71，与 correct 相关性 0.245 → 0.293。
    """
    if not text1 or not text2:
        return 0.0

    try:
        from model.factory import huggingface_embed_model
        from sklearn.metrics.pairwise import cosine_similarity

        emb = huggingface_embed_model.embed_documents([text1, text2])
        return round(float(cosine_similarity([emb[0]], [emb[1]])[0][0]), 4)

    except Exception as e:
        # 嵌入失败时回退到 TF-IDF 词法相似度，保证评估不中断
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(
                ngram_range=(1, 3),
                stop_words='english',
                min_df=1
            )
            tfidf_matrix = vectorizer.fit_transform([text1.lower(), text2.lower()])
            if tfidf_matrix.nnz == 0:
                return 0.0
            from sklearn.metrics.pairwise import cosine_similarity
            return round(float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]), 4)
        except Exception:
            with LOCK:
                print(f"计算余弦相似度错误: {str(e)}")
            return 0.0


def calculate_rouge_l(text1: str, text2: str) -> float:
    """计算两个文本之间的 ROUGE-L 分数"""
    if not text1 or not text2:
        return 0.0

    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        scores = scorer.score(text1, text2)
        return scores['rougeL'].fmeasure
    except Exception as e:
        with LOCK:
            print(f"  [ROUGE-L 计算错误]: {str(e)}")
        return 0.0


def calculate_advanced_metrics(predicted: str, answer: str) -> Dict[str, float]:
    """计算 BLEU-1 ~ BLEU-4 和 METEOR 分数"""
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score

    results = {k: 0.0 for k in ['BLEU1', 'BLEU2', 'BLEU3', 'BLEU4', 'METEOR']}

    if not predicted or not answer:
        return results

    pred_tokens = predicted.lower().split()
    ans_tokens = answer.lower().split()
    ans_tokens_list = [ans_tokens]

    smoothie = SmoothingFunction().method1
    weights = [(1, 0, 0, 0), (0.5, 0.5, 0, 0), (0.33, 0.33, 0.33, 0), (0.25, 0.25, 0.25, 0.25)]

    for i, w in enumerate(weights):
        results[f'BLEU{i + 1}'] = round(
            sentence_bleu(ans_tokens_list, pred_tokens, weights=w, smoothing_function=smoothie), 4
        )

    try:
        results['METEOR'] = round(meteor_score(ans_tokens_list, pred_tokens), 4)
    except Exception:
        results['METEOR'] = 0.0

    return results


def calculate_all_metrics(predicted: str, answer: str) -> dict:
    """计算所有评估指标（cosine + ROUGE-L + BLEU + METEOR）"""
    results = {
        'cosine': calculate_cosine_similarity(predicted, answer),
        'ROUGEL': calculate_rouge_l(predicted, answer),
    }
    results.update(calculate_advanced_metrics(predicted, answer))
    return results


# ====================== 单行处理 ======================
OUTPUT_FIELD_NAMES = [
    'id', 'image', 'question', 'answer', 'predicted',
    'correct', 'cosine', 'ROUGEL', 'BLEU1', 'BLEU2', 'BLEU3', 'BLEU4', 'METEOR', 'IG', 'ID'
]


def process_single_row(row_data: tuple) -> dict:
    """
    处理单行数据：计算相似度 + 调用 API 判断匹配度

    row_data 格式：(row_num, row)
    """
    try:
        row_num, row = row_data

        id_str = str(row['id']) if pd.notna(row['id']) else ""
        image_path = str(row['image']) if pd.notna(row['image']) else ""
        question = str(row['question']) if pd.notna(row['question']) else ""
        answer = str(row['answer']) if pd.notna(row['answer']) else ""
        predicted = str(row['predicted']) if pd.notna(row['predicted']) else ""
        # 答案净化（再兜一道：输入 pred CSV 可能是净化前口径产出的）——默认关，ANSWER_CLEAN=1 生效
        if clean_enabled():
            predicted = clean_answer(predicted)
        # ⚠️ IG/ID 必须容缺：**原始预测表只有 5 列**（id/image/question/answer/predicted），
        #    IG/ID 是判题自己产出的、只有当输入是"上一次的判题表"时才存在。
        #    硬取 `row['IG']` 会让**整表每一行**抛 KeyError → 全部落进错误分支 → 写出
        #    predicted 全空、指标全 0 的废表，且 0.5 分钟就跑完（异常很快）。
        #    2026-09-29 实测：SkyEyeGPT / TinyGPT-V 的 8 个 `_post` 格（4 万行）因此被判废，
        #    而完成度四条判据（行数/id 覆盖/占位行/判题行数）全都显示"正常完成"。
        #    IG/ID 不参与 correct/cosine/ROUGE/BLEU/METEOR，缺则取 0 即可。
        ig_val = float(row['IG']) if 'IG' in row.index and pd.notna(row['IG']) else 0.0
        id_val = float(row['ID']) if 'ID' in row.index and pd.notna(row['ID']) else 0.0

        with LOCK:
            print(f" 正在处理行 {row_num} | ID：{id_str} | 问题摘要：{question[:50]}...")

        cosine_sim = calculate_cosine_similarity(predicted, answer)
        rouge_l = calculate_rouge_l(predicted, answer)
        # ⚠️ 空预测**直接判 0，不送 LLM 裁判**（2026-09-22 实测教训）：
        #    模型没吐出任何内容时判题模型会把它当成"无可反驳"而判**匹配**——
        #    实测 doubao-seed-2-0-mini 对空预测有 **92% 判为 1**，
        #    把 agent-text-tinygptv 的 correct 从真实水平虚高到 0.6722
        #    （同批数据 cosine 仅 0.1362、ROUGE-L 仅 0.0135，自相矛盾）。
        #    空答案不可能语义匹配，判 0 既省 API 又更准确。
        if not predicted.strip():
            correct = "0"
        else:
            correct = call_chat_api(question, answer, predicted)
        adv_metrics = calculate_advanced_metrics(predicted, answer)

        result = {
            "id": id_str,
            "image": image_path,
            "question": question,
            "answer": answer,
            "predicted": predicted,
            "correct": correct,
            "cosine": round(cosine_sim, 4),
            "ROUGEL": round(rouge_l, 4),
            "BLEU1": adv_metrics['BLEU1'],
            "BLEU2": adv_metrics['BLEU2'],
            "BLEU3": adv_metrics['BLEU3'],
            "BLEU4": adv_metrics['BLEU4'],
            "METEOR": adv_metrics['METEOR'],
            "status": "success",
            "IG": ig_val,
            "ID": id_val,
        }

        with LOCK:
            print(f" 行 {row_num} 处理完成 | 匹配结果：{correct} | 余弦相似度：{cosine_sim:.4f} | ROUGE-L：{rouge_l:.4f}")
        return result

    except Exception as e:
        error_msg = f" 行 {row_num} 处理失败：{str(e)}"
        with LOCK:
            print(error_msg)
        return {
            "id": "", "image": "", "question": "", "answer": "", "predicted": "",
            "correct": "0", "cosine": 0.0, "ROUGEL": 0.0,
            "BLEU1": 0.0, "BLEU2": 0.0, "BLEU3": 0.0, "BLEU4": 0.0, "METEOR": 0.0,
            "status": "failed", "IG": 0.0, "ID": 0.0, "error": error_msg
        }


# ====================== Benchmark 评估流水线 ======================
class Benchmarker:
    """Benchmark 评估器：并行评估 VQA 预测结果"""

    def __init__(
        self,
        input_csv_path: str,
        result_dir: str = "",
        base_filename: str = "benchmark",
        max_rows: int = 50000,
        max_workers: int = 30,
        print_report: bool = True
    ):
        self.input_csv_path = input_csv_path
        self.result_dir = result_dir
        self.base_filename = base_filename
        self.max_rows = max_rows
        self.max_workers = max_workers
        self.print_report = print_report
        self.results = []
        self.success_count = 0
        self.failed_count = 0
        self.total_time = 0.0

    def run(self, use_timestamp: bool = True) -> str:
        """
        执行 benchmark 评估流水线

        参数:
            use_timestamp: 是否在文件名中添加时间戳（默认 True）

        返回:
            str: 输出 CSV 路径
        """
        start_time = time.time()

        with LOCK:
            print("=" * 80)
            print("开始执行 VQA 结果评估流程（SAR-VQA 数据集）")
            print("=" * 80)

        # 1. 读取输入
        with LOCK:
            print("\n[步骤 1/4] 读取输入 CSV 文件...")

        if not os.path.exists(self.input_csv_path):
            with LOCK:
                print(f"错误：输入文件 {self.input_csv_path} 不存在")
            return None

        try:
            # ⚠️ 必须显式 utf-8-sig：预测表是带 BOM 写的（本项目其它读法都带这个参数，
            #    唯独这里漏了）。不带的话首列名会变成 `﻿id` → process_single_row 里
            #    `row['id']` 抛 KeyError → **整表每一行都落进错误分支**，写出一张
            #    predicted 全空、correct/cosine/ROUGEL 全 0 的废表，而且 0.5 分钟就跑完
            #    （异常很快）。2026-09-29 实测：SkyEyeGPT / TinyGPT-V 的 8 个 `_post` 格
            #    （共 4 万行）就是这么被判废的，而完成度四条判据（行数/id 覆盖/占位行/
            #    判题行数）全都显示"正常完成"。
            df = pd.read_csv(self.input_csv_path, encoding="utf-8-sig")
            with LOCK:
                print(f"成功读取 CSV 文件 | 总行数：{len(df)} | 列名：{list(df.columns)}")

            if self.max_rows > 0 and len(df) > self.max_rows:
                df = df.head(self.max_rows)
                with LOCK:
                    print(f"已限制处理行数为前 {self.max_rows} 行")

            all_data = [(idx + 2, row) for idx, row in df.iterrows()]

        except Exception as e:
            with LOCK:
                print(f"读取 CSV 文件失败：{e}")
            return None

        total_rows = len(all_data)
        with LOCK:
            print(f"完成 CSV 文件读取 | 有效数据行数：{total_rows}")

        # 2. 并行处理
        with LOCK:
            print("\n[步骤 2/4] 启动并行处理任务...")

        actual_workers = min(self.max_workers, total_rows) if total_rows else 1
        with LOCK:
            print(f"并行配置 | 最大线程数：{actual_workers} | 待处理任务数：{total_rows}")

        if total_rows == 0:
            with LOCK:
                print("无有效数据可处理")
        else:
            with ThreadPoolExecutor(max_workers=actual_workers) as executor:
                future_to_row = {executor.submit(process_single_row, data): data for data in all_data}

                with LOCK:
                    print(f"\n开始处理任务（共 {len(future_to_row)} 个），请等待...")

                for idx, future in enumerate(concurrent.futures.as_completed(future_to_row), start=1):
                    try:
                        result = future.result()
                        self.results.append(result)

                        if result.get("status") == "success":
                            self.success_count += 1
                        else:
                            self.failed_count += 1

                        progress = (idx / total_rows) * 100
                        with LOCK:
                            print(f"\n处理进度：{idx}/{total_rows} ({progress:.1f}%) | 成功：{self.success_count} | 失败：{self.failed_count}")

                    except Exception as e:
                        self.failed_count += 1
                        with LOCK:
                            print(f"任务 {idx} 执行异常：{str(e)}")
                        self.results.append({"status": "error", "error": str(e)})

        # 3. 写入结果
        with LOCK:
            print("\n[步骤 3/4] 写入评估结果到 CSV 文件...")

        os.makedirs(self.result_dir, exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        if use_timestamp:
            output_csv_path = os.path.join(self.result_dir, f"{self.base_filename}_{timestamp}.csv")
        else:
            output_csv_path = os.path.join(self.result_dir, f"{self.base_filename}.csv")
        latest_csv_path = os.path.join(self.result_dir, f"{self.base_filename}_latest.csv")

        with open(output_csv_path, mode='w', newline='', encoding='utf-8') as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_FIELD_NAMES)
            csv_writer.writeheader()
            for result in self.results:
                write_data = {k: v for k, v in result.items() if k in OUTPUT_FIELD_NAMES}
                csv_writer.writerow(write_data)

        with LOCK:
            print(f"带时间戳的结果文件写入完成 | 路径：{output_csv_path}")

        try:
            shutil.copy2(output_csv_path, latest_csv_path)
            with LOCK:
                print(f"Latest 版本文件生成完成 | 路径：{latest_csv_path}")
        except Exception as e:
            with LOCK:
                print(f"Latest 版本文件复制失败：{str(e)}")

        # 4. 统计报告（统计指标统一由调用方在流程末尾汇总展示，此处可关闭）
        if self.print_report:
            self._print_report(start_time)

        self.total_time = time.time() - start_time
        return output_csv_path

    def _print_report(self, start_time: float):
        """打印评估统计报告"""
        total_time = time.time() - start_time
        minutes = int(total_time // 60)
        seconds = total_time % 60

        with LOCK:
            print("\n[步骤 4/4] 生成评估统计报告...")
            print("=" * 80)
            print("SAR-VQA 结果评估统计报告")
            print("=" * 80)
            print(f"总执行耗时：{minutes}分{seconds:.2f}秒")
            print(f"总处理数据行数：{len(self.results)}")
            print(f"成功处理行数：{self.success_count}")
            print(f"失败处理行数：{self.failed_count}")
            if self.results:
                print(f"处理成功率：{(self.success_count / len(self.results) * 100):.2f}%")

        if self.results:
            success_results = [r for r in self.results if r.get("status") == "success"]
            if success_results:
                avg_cosine = np.mean([r['cosine'] for r in success_results])
                avg_rouge = np.mean([r['ROUGEL'] for r in success_results])
                avg_ig = np.mean([r['IG'] for r in success_results])
                avg_id = np.mean([r['ID'] for r in success_results])
                match_count = sum(1 for r in success_results if r['correct'] == '1')
                match_rate = match_count / len(success_results) if success_results else 0

                with LOCK:
                    print(f"\n语义匹配统计（仅成功行）：")
                    print(f"   - 匹配数：{match_count} | 总成功数：{len(success_results)}")
                    print(f"   - 语义匹配率：{match_rate:.4f} ({match_rate * 100:.2f}%)")
                    print(f"\n相似度统计（仅成功行）：")
                    print(f"   - 平均余弦相似度：{avg_cosine:.4f}")
                    print(f"   - 平均 ROUGE-L 分数：{avg_rouge:.4f}")
                    print(f"   - 平均信息增益度 IG：{avg_ig:.4f}")
                    print(f"   - 平均信息密度 ID：{avg_id:.4f}")
            else:
                with LOCK:
                    print("\n无成功处理的数据，无法计算相似度和匹配率")

        with LOCK:
            print("\n整个评估流程执行完成！")
            print("=" * 80)

    def check_input_csv_structure(self) -> bool:
        """检查输入 CSV 文件的结构和列名"""
        try:
            with open(self.input_csv_path, mode='r', newline='', encoding='utf-8') as file:
                csv_reader = csv.reader(file)
                headers = next(csv_reader)
                print("输入 CSV 文件结构检查:")
                print(f"列名：{headers}")
                print(f"预期最少列数：5 (id, image, question, answer, predicted)")
                print(f"实际列数：{len(headers)}")

                print("\n前 5 行数据预览:")
                for i, row in enumerate(csv_reader):
                    if i >= 5:
                        break
                    print(f"行 {i + 2}: {row[:7]}")
            return True
        except Exception as e:
            print(f"检查 CSV 文件结构失败：{e}")
            return False
