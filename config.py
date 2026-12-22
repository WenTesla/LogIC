# -*- coding: utf-8 -*-
"""LogIC 全局配置（单文件）。

分区约定：
  1. 路径与数据
  2. 推理后端（Ollama / DeepSeek API）
  3. 模型超参与权重路径
  4. 兼容导出（旧变量名 / 历史提示词）

本文件只放配置常量，不导入 core 中的业务实现（第 4 节的提示词常量除外，
core/prompts.py 本身不依赖 config，无循环导入）。
"""
import os
from pathlib import Path

from core.prompts import SYSTEM_INSTRUCTION_V2, USER_INSTRUCTION_TEMPLATE_V2  # noqa: F401


# ============================================================================
# 1. 路径与数据
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
HDFS_OUTPUT_ROOT = OUTPUT_DIR / "HDFS"

DATASET = "HDFS"  # 数据集名称（BGL / HDFS / Spirit / Thunderbird / Hadoop）
TEACHER_MODEL = "Qwen3-0.6B"  # 蒸馏教师模型名称（预留）


# ============================================================================
# 2. 推理后端：Ollama（本地）/ DeepSeek（API）
# ============================================================================
# 2.1 Ollama 本地推理与 CoT 生成
OLLAMA_MODEL_NAME = "modelscope.cn/Qwen/Qwen3-32B-GGUF:latest"
OLLAMA_OUTPUT_FILE = str(DATA_DIR / DATASET / "cot_dataset.jsonl")

# 2.2 DeepSeek API（CoT 生成）
API_KEY = os.getenv("DEEPSEEK_API_KEY")  # 不设占位密钥，未配置时直接报错
BASE_URL = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-reasoner"
API_OUTPUT_FILE = str(DATA_DIR / DATASET / "cot_dataset_deepseek.jsonl")
MAX_RETRIES = 3
RETRY_DELAY = 5  # 秒
MAX_TOKENS = 1024

# 2.3 采样参数（Ollama 与 DeepSeek API 共用）
TEMPERATURE = 0
TOP_P = 0.8


# ============================================================================
# 3. 模型超参与权重路径
# ============================================================================
# 公共默认值；各规格只覆写有差异的字段
_LORA_DEFAULTS = dict(
    max_length=32768,
    epochs=2,
    lora_dropout=0,
    lora_r=16,
    lora_alpha=32,
    recommended_lr=5e-4,
    recommended_batch_size=8,
)

_MODEL_SPECS = {
    "0.6B": dict(
        model_name="Qwen3-0.6B", base_model="../models/Qwen3-0.6B",
        recommended_batch_size=64, recommended_lr=2e-4, lora_dropout=0.05,
        output_dir="./checkpoints/qwen3_lora_0.6b",
    ),
    "0.8B": dict(
        model_name="Qwen3.5-0.8B", base_model="../models/Qwen3.5-0.8B",
        recommended_batch_size=64, recommended_lr=2e-4, lora_dropout=0.05,
        output_dir="./checkpoints/qwen3_5_lora_0.8b",
    ),
    "1.7B": dict(
        model_name="Qwen3-1.7B", base_model="../models/Qwen3-1.7B",
        recommended_batch_size=8, recommended_lr=1e-4,
        lora_r=16, lora_alpha=32,
        output_dir="./checkpoints/qwen3_lora_1.7b",
    ),
    "2B": dict(
        model_name="Qwen3.5-2B", base_model="../models/Qwen3.5-2B",
        recommended_batch_size=12, recommended_lr=7e-4,
        lora_r=8, lora_alpha=16,
        output_dir="./checkpoints/qwen3.5_lora_2b",
    ),
    "4B": dict(
        model_name="Qwen3-4B", base_model="../models/Qwen3-4B",
        recommended_batch_size=8, lora_r=16, lora_alpha=24,
        output_dir="./checkpoints/qwen3_lora_4b",
    ),
    "4B Instruction": dict(
        model_name="Qwen3-4B-Instruction",
        base_model="../models/Qwen3-4B-Instruct-2507",
        recommended_batch_size=16, lora_r=32, lora_alpha=64,
        output_dir="./checkpoints/qwen3_lora_4b_instruction",
    ),
    "8B": dict(
        model_name="Qwen3-8B", base_model="../models/Qwen3-8B",
        output_dir="./checkpoints/qwen3_lora_8b",
        recommended_batch_size=8, lora_r=16, lora_alpha=32,
        # output_dir="./checkpoints/qwen3_lora_8b_instruction",
    ),
    "9B": dict(
        model_name="Qwen3.5-9B", base_model="../models/Qwen3.5-9B",
        output_dir="./checkpoints/qwen3.5_lora_9b",
    ),
    "14B": dict(
        model_name="Qwen3-14B", base_model="../models/Qwen3-14B",
        output_dir="./checkpoints/qwen3_lora_14b",
    ),
}

QWEN3_MODELS = {size: {**_LORA_DEFAULTS, **spec} for size, spec in _MODEL_SPECS.items()}


def _lora_checkpoint(suffix: str) -> str:
    """训练完成的 LoRA 权重路径（与 Train.py 的保存规则一致）。"""
    return f"./checkpoints/{DATASET}/{suffix}_final"


MODEL_PATHS = {
    "lora": {
        "0.6B": _lora_checkpoint("qwen3_lora_0.6b"),
        "0.8B": _lora_checkpoint("qwen3_5_lora_0.8b"),
        "1.7B": _lora_checkpoint("qwen3_lora_1.7b"),
        "2B": _lora_checkpoint("qwen3_5_lora_2b"),
        "2B_2": _lora_checkpoint("qwen3_5_lora_2b"),  # 历史别名，等同 2B
        "4B": _lora_checkpoint("qwen3_lora_4b"),
        "4B Instruction": _lora_checkpoint("qwen3_lora_4b_instruction"),
        "8B": _lora_checkpoint("qwen3_lora_8b"),
        "9B": _lora_checkpoint("qwen3_5_lora_9b"),
        "14B": _lora_checkpoint("qwen3_lora_14b"),
    }
}
