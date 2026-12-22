# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import time
import os
from typing import List, Dict, Optional, Any
from ollama import chat, ChatResponse
from ollama._types import ResponseError
from typing import List, Tuple, Dict, Any
import pandas as pd
from tqdm import tqdm
import os

from config import DATASET, OLLAMA_MODEL_NAME, OLLAMA_OUTPUT_FILE, TEMPERATURE, TOP_P
from core.prompts import SYSTEM_INSTRUCTION_COT
from core.models.base import BaseQwenModel



def parse_json_content(content: str) -> Optional[Dict[str, Any]]:
    """
    清理并解析模型输出的 JSON 内容
    处理可能存在的 Markdown 代码块标记
    """
    try:
        # 移除可能的 markdown 代码块标记
        cleaned_content = content.replace("```json", "").replace("```", "").strip()
        # 尝试查找第一个 '{' 和最后一个 '}' 以应对多余文本
        start_idx = cleaned_content.find('{')
        end_idx = cleaned_content.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = cleaned_content[start_idx:end_idx+1]
            return json.loads(json_str)
        else:
            return None
    except json.JSONDecodeError:
        return None

def generate_cot_response(data: List[Tuple[str, int]]):
    """调用 Ollama 生成思维链响应"""
    results = []
    for text, label in tqdm(data, desc="生成COT响应"):
        # label 反向转换
        label = "anomalous" if label == 1 else "normal"
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION_COT.format(Label=label)},
            {"role": "user", "content": str(text)}
        ]
        try:
            response: ChatResponse = chat(
                model=OLLAMA_MODEL_NAME,
                messages=messages,
                options={
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "num_predict": 1024
                },
                stream=False,
                think=True
            )
            COT=response.message.thinking
            content = response.message.content
            results.append({"text": text, "label": label, "content": content, "cot": COT})
        except ResponseError as e:
            print(f"Ollama 响应错误：{str(e)}")
            continue
        except Exception as e:
            print(f"未知错误：{str(e)}")
            continue
    return results

def main():
    print(f"正在初始化数据构建任务...")
    print(f"模型：{OLLAMA_MODEL_NAME}")
    
    # 检查模型可用性
    try:
        chat(model=OLLAMA_MODEL_NAME, messages=[{'role': 'user', 'content': 'ping'}])
        print("模型连接检查通过。")
    except Exception as e:
        print(f"模型连接失败，请确认 Ollama 服务已启动且模型已拉取：{e}")
        return

    # ✅ 正确解包返回值
    train_data, _ = BaseQwenModel.load_data(sample_method="random", sample_ratio=0.01)  # 仅使用0.1%的数据进行测试
    # 创建输出文件
    os.makedirs(os.path.dirname(OLLAMA_OUTPUT_FILE), exist_ok=True)
    # 只选择异常样本进行COT生成，或者根据需要选择全部样本
    train_data = [(text, label) for text, label in train_data if label == 1]  # 仅使用异常样本
    results=generate_cot_response(train_data)  # 测试调用，获取示例输出

    # 保存为jsonl格式
    with open(OLLAMA_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in results:
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + '\n')
    print(f"数据集生成完成，已保存到 {OLLAMA_OUTPUT_FILE}")
    

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n任务被用户中断，进度已保存。")
    except Exception as e:
        print(f"\n发生未预期错误：{e}")