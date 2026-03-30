# -*- coding: utf-8 -*-
"""
DeepSeek COT 数据集构建脚本（远程 API 调用版）
支持调用 DeepSeek 系列模型生成思维链响应
"""

import json
import time
import os
from typing import List, Dict, Optional, Any
from openai import OpenAI  # DeepSeek API 兼容 OpenAI 格式
from openai._exceptions import APIError, RateLimitError, AuthenticationError
from typing import List, Tuple, Dict, Any
import pandas as pd
from tqdm import tqdm
import os

from models_config import DATASET
from Prompts import SYSTEM_INSTRUCTION_COT
from base_model import BaseQwenModel

# ================= 配置区域 =================
# DeepSeek API 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-9ea6403fde8f40c78f2cf7ea51a8f2b1")  # 建议通过环境变量设置
DEEPSEEK_BASE_URL = "https://api.deepseek.com"  # DeepSeek 官方 API 地址
# 模型名称：推荐使用支持 reasoning 的模型，如 deepseek-reasoner 或 deepseek-chat
MODEL_NAME = "deepseek-reasoner"  # 或 "deepseek-chat"

OUTPUT_FILE = os.path.join("data", DATASET, "cot_dataset_deepseek.jsonl")  # 输出数据集文件
SLEEP_INTERVAL = 1.0              # 请求间隔时间 (秒)，防止速率限制
TEMPERATURE = 0.0                 # 生成温度，较低值有利于逻辑稳定性
MAX_TOKENS = 2048                 # 最大生成长度
MAX_RETRIES = 3                   # 单次请求最大重试次数
RETRY_DELAY = 2.0                 # 重试等待时间 (秒)
# ===========================================


def init_deepseek_client() -> OpenAI:
    """初始化 DeepSeek API 客户端"""
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY.startswith("sk-xxx"):
        raise ValueError(
            "请设置有效的 DEEPSEEK_API_KEY！\n"
            "可通过以下方式配置：\n"
            "1. 代码中直接赋值: DEEPSEEK_API_KEY = 'sk-xxx'\n"
            "2. 环境变量: export DEEPSEEK_API_KEY='sk-xxx'"
        )
    
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        timeout=60.0,  # 请求超时时间 (秒)
        max_retries=2  # 客户端内置重试次数
    )
    return client




def generate_cot_response_with_retry(client: OpenAI, text: str, label: str) -> Optional[Dict[str, Any]]:
    """
    调用 DeepSeek API 生成思维链响应（带重试机制）
    
    Args:
        client: DeepSeek API 客户端
        text: 输入日志文本
        label: 标签 ("anomalous" 或 "normal")
    
    Returns:
        包含原始文本、标签、回复内容和思维链的字典，失败时返回 None
    """
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION_COT.format(Label=label)},
        {"role": "user", "content": str(text)}
    ]
    
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=TEMPERATURE,
                top_p=0.8,
                max_tokens=MAX_TOKENS,
                stream=False,
                # DeepSeek reasoning 模型专用参数（如支持）
                # extra_body={"enable_thinking": True}  # 根据 API 文档调整
            )
            
            # 提取回复内容
            content = response.choices[0].message.content
            
            # 提取思维链（DeepSeek reasoning 模型可能返回 reasoning_content 字段）
            cot = getattr(response.choices[0].message, "reasoning_content", None)
            if cot is None and hasattr(response.choices[0].message, "thinking"):
                cot = response.choices[0].message.thinking
            
            return {
                "text": text,
                "label": label,
                "content": content,
                "cot": cot
            }
            
        except RateLimitError as e:
            print(f"⚠️  速率限制错误（第 {attempt+1}/{MAX_RETRIES} 次重试）: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                wait_time = RETRY_DELAY * (2 ** attempt)  # 指数退避
                print(f"   等待 {wait_time:.1f} 秒后重试...")
                time.sleep(wait_time)
            else:
                print(f"❌ 达到最大重试次数，跳过该样本")
                return None
                
        except AuthenticationError as e:
            print(f"❌ API 认证失败，请检查 DEEPSEEK_API_KEY: {str(e)}")
            return None
            
        except APIError as e:
            print(f"⚠️  API 错误（第 {attempt+1}/{MAX_RETRIES} 次重试）: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                print(f"❌ 达到最大重试次数，跳过该样本")
                return None
                
        except Exception as e:
            print(f"⚠️  未知错误（第 {attempt+1}/{MAX_RETRIES} 次重试）: {type(e).__name__}: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                print(f"❌ 达到最大重试次数，跳过该样本")
                return None
    
    return None


def generate_cot_dataset(data: List[Tuple[str, int]], client: OpenAI) -> List[Dict[str, Any]]:
    """批量调用 DeepSeek API 生成 COT 数据集"""
    results = []
    success_count = 0
    fail_count = 0
    
    for idx, (text, label) in enumerate(tqdm(data, desc="生成 COT 响应")):
        # label 反向转换
        label_str = "anomalous" if label == 1 else "normal"
        
        result = generate_cot_response_with_retry(client, text, label_str)
        
        if result is not None:
            results.append(result)
            success_count += 1
        else:
            fail_count += 1
        
        # 请求间隔控制，避免触发速率限制
        # if SLEEP_INTERVAL > 0 and idx < len(data) - 1:
        #     time.sleep(SLEEP_INTERVAL)
        
        # 每 100 条打印一次进度统计
        if (idx + 1) % 100 == 0:
            tqdm.write(f"✓ 成功: {success_count} | ✗ 失败: {fail_count} | 总计: {idx+1}")
    
    print(f"\n📊 生成完成: 成功 {success_count}/{len(data)} 条, 失败 {fail_count} 条")
    return results


def main():
    print(f"🚀 正在初始化 DeepSeek COT 数据集构建任务...")
    print(f"模型：{MODEL_NAME}")
    print(f"输出文件：{OUTPUT_FILE}")
    print(f"API 端点：{DEEPSEEK_BASE_URL}")
    
    # 1. 初始化 API 客户端
    try:
        client = init_deepseek_client()
        # 连接测试
        test_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hello, please respond with 'OK'."}],
            max_tokens=10,
            temperature=0
        )
        print(f"✓ API 连接测试成功: {test_response.choices[0].message.content.strip()}")
    except Exception as e:
        print(f"❌ API 初始化失败: {e}")
        return

    # 2. 加载数据
    print(f"📦 加载数据集: {DATASET}")
    train_data, test_data = BaseQwenModel.load_data(sample_ratio=0.001)
    print(f"✓ 训练集样本数: {len(train_data)}")
    
    # 3. 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    # 4. 生成 COT 响应
    print(f"🔮 开始调用 DeepSeek API 生成思维链响应...")
    start_time = time.time()
    results = generate_cot_dataset(train_data, client)
    elapsed_time = time.time() - start_time
    print(f"⏱️  总耗时: {elapsed_time/60:.2f} 分钟")
    
    # 5. 保存结果（JSONL 格式）
    if results:
        with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
            for item in results:
                json_line = json.dumps(item, ensure_ascii=False)
                f.write(json_line + '\n')
        print(f"✅ 数据集生成完成，已保存到: {OUTPUT_FILE}")
        print(f"📈 有效样本数: {len(results)}")
    else:
        print("⚠️  未生成任何有效样本，请检查日志排查问题")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  任务被用户中断")
    except Exception as e:
        print(f"\n❌ 发生未预期错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()