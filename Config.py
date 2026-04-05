# -*- coding: utf-8 -*-
"""
Qwen3 & Qwen 3.5模型配置文件
定义不同规模的模型参数和配置
"""
import os

DATASET = "Spirit" # 数据集名称（如BGL、HDFS,Spirit等）
TEACHER_MODEL = "Qwen3-0.6B" # 教师模型名称（如Qwen3-0.6B、Qwen3-1.7B等）

# 本地生成CoT部分，用于蒸馏
OLLAMA_MODEL_NAME = "modelscope.cn/Qwen/Qwen3-32B-GGUF:latest" # Ollama部署的大参数模型名称
OLLAMA_OUTPUT_FILE = os.path.join("data", DATASET, "cot_dataset.jsonl")  # 生成CoT的文件路径
TEMPERATURE = 0 # Ollama生成温度，较低值有利于逻辑稳定性
TOP_P = 0.8 # Ollama生成的top_p参数，控制生成的多样性

# 调用API生成CoT部分
API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-xxx")  # 替换为你的 DeepSeek API Key
BASE_URL = "https://api.deepseek.com/v1"  # DeepSeek API 基础 URL
MODEL_NAME = "deepseek-reasoner"  # 推荐使用支持 reasoning 的模型，如 deepseek-reasoner 或 deepseek-chat
API_OUTPUT_FILE = os.path.join("data", DATASET, "cot_dataset_deepseek.jsonl")  # 调用API生成CoT的文件路径
MAX_RETRIES = 3  # API调用失败时的最大重试次数
RETRY_DELAY = 5  # 重试间隔时间（秒）
MAX_TOKENS = 1024  # API生成的最大token数，确保足够容纳COT内容



QWEN3_MODELS = {
    "0.6B": {
        "model_name": "Qwen3-0.6B",
        "base_model": "../models/Qwen3-0.6B",
        "max_length": 32768,
        "recommended_batch_size": 64,
        # "recommended_lr": 1e-3,
        "recommended_lr": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        "lora_dropout": 0.05,
        # "target_modules": ""
        "output_dir": "./checkpoints/qwen3_lora_0.6b"
    },
    "0.8B": {
        "model_name": "Qwen3.5-0.8B",
        "base_model": "../models/Qwen3.5-0.8B",
        "max_length": 32768,
        "recommended_batch_size": 64,
        # "recommended_lr": 1e-3,
        "recommended_lr": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        "lora_dropout": 0.05,   
        "output_dir": "./checkpoints/qwen3_5_lora_0.8b"
    },
    "1.7B": {
        "model_name": "Qwen3-1.7B",
        "base_model": "../models/Qwen3-1.7B",
        "max_length": 32768,
        "recommended_batch_size": 32,
        "recommended_lr": 1e-4,
        "lora_r": 24,
        "lora_alpha": 48,
        "lora_dropout": 0,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_lora_1.7b"
    },
    "2B": {
        "model_name": "Qwen3.5-2B",
        "base_model": "../models/Qwen3.5-2B",
        "max_length": 32768,
        "recommended_batch_size": 24,
        "recommended_lr": 7e-4,
        "lora_r": 24,
        "lora_alpha": 48,
        "lora_dropout": 0,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3.5_lora_2b"
    },
    "4B": {
        "model_name": "Qwen3-4B",
        "base_model": "../models/Qwen3-4B",
        "max_length": 32768,
        "recommended_batch_size": 16,
        "recommended_lr": 5e-4,
        "lora_dropout": 0,
        "lora_r": 32,
        "lora_alpha": 64,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_lora_4b"
    },
    "4B Instruction": {
        "model_name": "Qwen3-4B-Instruction",
        "base_model": "../models/Qwen3-4B-Instruct-2507",
        "max_length": 32768,
        "recommended_batch_size": 16,
        "recommended_lr": 5e-4,
        "lora_dropout": 0,
        "lora_r": 32,
        "lora_alpha": 64,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_lora_4b_instruction"
    },
    "8B": {
        "model_name": "Qwen3-8B",
        "base_model": "../models/Qwen3-8B",
        "max_length": 32768,
        "recommended_batch_size": 8,
        "recommended_lr": 5e-4,
        "lora_dropout": 0,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_lora_8b"
    },
    "9B":{
        "model_name": "Qwen3.5-9B",
        "base_model": "../models/Qwen3.5-9B",
        "max_length": 32768,
        "recommended_batch_size": 8,
        "recommended_lr": 5e-4,
        "lora_dropout": 0,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3.5_lora_9b"
    },
    "14B": { # 3090 24G显存无法训练14B模型，使用3090 24G显卡
        "model_name": "Qwen3-14B",
        "base_model": "../models/Qwen3-14B",
        "max_length": 32768,
        "recommended_batch_size": 8,
        "recommended_lr": 5e-4,
        "lora_dropout": 0,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_lora_14b"
    },
}

MODEL_PATHS = {
    "lora": {
        "0.6B": f"./checkpoints/{DATASET}/qwen3_lora_0.6b_final",
        "0.8B": f"./checkpoints/{DATASET}/qwen3_5_lora_0.8b_final",
        "1.7B": f"./checkpoints/{DATASET}/qwen3_lora_1.7b_final",
        "2B": f"./checkpoints/{DATASET}/qwen3_5_lora_2b_final",
        "2B_2": f"./checkpoints/{DATASET}/qwen3_5_lora_2b_final",
        "4B": f"./checkpoints/{DATASET}/qwen3_lora_4b_final",
        "4B Instruction": f"./checkpoints/{DATASET}/qwen3_lora_4b_instruction_final",
        "8B": f"./checkpoints/{DATASET}/qwen3_lora_8b_final",
        "9B": f"./checkpoints/{DATASET}/qwen3_5_lora_9b_final",
        "14B": f"./checkpoints/{DATASET}/qwen3_lora_14b_final",
    }
}



# 系统提示词V2,要求以JSON格式输出结果，包含预测标签
# --- 系统提示词 V2 (JSON 格式) ---
# --- 系统提示词 V2 (精简增强版) ---
SYSTEM_INSTRUCTION_V2 = (
    "You are a Log Anomaly Detection Expert.\n\n"
    "**TASK**:\n"
    "Analyze the provided log sequence and classify it as normal or anomalous.\n\n"
    "**CLASSIFICATION RULES**:\n"
    "- 0 = Normal: Standard patterns, routine logs, no errors\n"
    "- 1 = Anomalous: Errors, warnings, exceptions, unexpected patterns\n\n"
    "**OUTPUT FORMAT** (STRICT):\n"
    "- Return ONLY a valid JSON object with EXACTLY one key: \"label\"\n"
    "- \"label\" must be an integer: 0 or 1\n"
    "- NO markdown blocks (no ```)\n"
    "- NO explanations, NO text before/after the JSON\n"
    "- Example format: {\"label\": 0}\n\n"
    "**EXAMPLES**:\n"
    "Input: ['instruction cache parity error corrected']"
    "Output: {\"label\": 0}\n\n"
    "Input: ['<*> double-hummer alignment exceptions','instruction cache parity error corrected']"
    "Output: {\"label\": 1}\n\n"
    "⚠️ CRITICAL: Do not output any reasoning, confidence, or additional fields."
)


# --- 用户指令模板 V2 ---
USER_INSTRUCTION_TEMPLATE_V2 = (
    "Log Sequence:\n"
    "<logs>\n{text}\n</logs>\n\n"
    "Classification Result:"
)






